import numpy as np
import matplotlib.pyplot as plt
from collections import Counter



# ==========================================
# 1. 1 CV + 2 CT + 泊松杂波
# ==========================================
def generate_simple_scenario(steps=25, area_size=120):
    """生成无交叉的 3 目标场景，杂波数量服从 Poisson(10)"""
    np.random.seed(42)
    raw_data = []

    # 目标初始状态定义: [x, y, v, theta, omega]
    targets = [
        {'id': 1, 'state': [10.0, 50.0, 2.5, 0.0, 0.0]},   # T1 (CV)
        {'id': 2, 'state': [10.0, 80.0, 2.0, 0.0, 0.2]},   # T2 (CT)
        {'id': 3, 'state': [20.0, 20.0, 2.0, 0.0, 0.15]}  # T3 (CT)
    ]

    total_true_targets = 0

    # 保存真实轨迹：每个目标 id 对应一条轨迹
    truth_tracks = {tg['id']: [] for tg in targets}

    for t in range(steps):
        # 1. 泊松杂波
        num_clutter = np.random.poisson(lam=30)
        for _ in range(num_clutter):
            x = np.random.uniform(0, area_size)
            y = np.random.uniform(0, area_size)
            energy = np.random.uniform(6.0, 8.0)
            raw_data.append([x, y, t, energy, 0])

        # 2. 真实目标
        for tg in targets:
            x, y, v, theta, omega = tg['state']

            # 运动更新
            if abs(omega) < 1e-5:  # CV
                x += v * np.cos(theta)
                y += v * np.sin(theta)
            else:  # CT
                x += (v / omega) * (np.sin(theta + omega) - np.sin(theta))
                y -= (v / omega) * (np.cos(theta + omega) - np.cos(theta))
                theta += omega

            tg['state'] = [x, y, v, theta, omega]

            # 保存真实轨迹点
            truth_tracks[tg['id']].append([x, y, t])

            # 带噪声观测
            obs_x = x + np.random.normal(0, 0.5)
            obs_y = y + np.random.normal(0, 0.5)
            energy = np.random.normal(loc=12.0, scale=1.0)

            raw_data.append([obs_x, obs_y, t, energy, tg['id']])
            total_true_targets += 1

    # 转成 numpy
    for k in truth_tracks:
        truth_tracks[k] = np.array(truth_tracks[k])

    return np.array(raw_data), total_true_targets, truth_tracks


# ==========================================
# 2. 张量投票数据关联核心
# ==========================================
def tensor_voting_association(points, sigma=5.0, c_penalty=40.0, saliency_th=2.0):
    """
    sigma: 尺度参数，控制感受野大小 (应略大于目标最大帧间位移)
    c_penalty: 曲率惩罚系数，越大越要求轨迹平滑
    saliency_th: 提取航迹的种子点显著度门限
    """
    N = len(points)
    tensors = np.zeros((N, 2, 2))

    # 利用能量初始化张量
    for i in range(N):
        energy = points[i, 3]
        tensors[i] = energy * np.eye(2)

    # 张量投票
    for i in range(N):
        p_i = points[i, :2]
        t_i = points[i, 2]

        for j in range(N):
            if i == j:
                continue

            t_j = points[j, 2]

            # 仅在相邻帧进行投票
            if abs(t_i - t_j) == 1:
                p_j = points[j, :2]
                vec = p_j - p_i
                dist_sq = np.sum(vec ** 2)

                weight = np.exp(-dist_sq / (sigma ** 2))

                if dist_sq > 1e-5 and weight > 1e-3:
                    direction_mat = np.outer(vec, vec) / dist_sq
                    tensors[i] += weight * direction_mat

    # 提取显著性和主方向
    saliency = np.zeros(N)
    principal_dirs = np.zeros((N, 2))

    for i in range(N):
        eigvals, eigvecs = np.linalg.eigh(tensors[i])

        # 从大到小排序
        idx = eigvals.argsort()[::-1]
        eigvals = eigvals[idx]
        eigvecs = eigvecs[:, idx]

        # 显著性应为标量
        saliency[i] = eigvals[0] - eigvals[1]
        principal_dirs[i] = eigvecs[:, 0]

    # 轨迹缝合
    trajectories = []
    visited = np.zeros(N, dtype=bool)
    seed_indices = np.argsort(saliency)[::-1]

    for start_idx in seed_indices:
        if visited[start_idx] or saliency[start_idx] < saliency_th:
            continue

        track = [start_idx]
        visited[start_idx] = True
        curr_idx = start_idx

        while True:
            t_curr = points[curr_idx, 2]
            p_curr = points[curr_idx, :2]
            e1_curr = principal_dirs[curr_idx]


            candidates = np.where((points[:, 2] == t_curr + 1) & (~visited))[0]
            if len(candidates) == 0:
                break

            best_match = -1
            max_affinity = -np.inf

            for cand in candidates:
                vec = points[cand, :2] - p_curr
                dist = np.linalg.norm(vec)

                if dist < 1e-5:
                    continue

                cos_theta = np.dot(vec / dist, e1_curr)
                sin2_theta = max(0.0, 1.0 - cos_theta ** 2)

                # 曲率平方近似
                kappa2 = (4.0 * sin2_theta) / (dist ** 2)

                affinity = np.exp(-(dist ** 2 + c_penalty * kappa2) / (sigma ** 2))

                if affinity > max_affinity:
                    max_affinity = affinity
                    best_match = cand

            if best_match != -1 and max_affinity > 0.05:
                track.append(best_match)
                visited[best_match] = True
                curr_idx = best_match
            else:
                break

        if len(track) >= 5:
            trajectories.append(track)

    return trajectories, saliency


# ==========================================
# 3. 评估与可视化
# ==========================================
def evaluate_and_plot(points, trajectories, saliency, total_targets, truth_tracks):
    correctly_associated = 0
    id_switches = 0

    plt.figure(figsize=(10, 8))

    # 所有观测点（含杂波）
    sc = plt.scatter(points[:, 0], points[:, 1], c=saliency, cmap='viridis',
                     marker='.', alpha=0.7, label='Measurements (Color=Saliency)')
    plt.colorbar(sc, label='Tensor Saliency ($S_{curve}$)')

    # 先画真实目标轨迹
    gt_colors = {1: 'cyan', 2: 'blue', 3: 'purple'}
    for tid, traj in truth_tracks.items():
        plt.plot(traj[:, 0], traj[:, 1],
                 linestyle='--', linewidth=2.5,
                 color=gt_colors.get(tid, 'black'),
                 marker='x', markersize=5,
                 label=f'Ground Truth T{tid}')

    # 再画提取出的航迹
    colors = ['r', 'g', 'orange', 'm', 'brown']
    for idx, track_indices in enumerate(trajectories):
        track_points = points[track_indices]
        track_ids = points[track_indices, 4].astype(int)

        target_ids = track_ids[track_ids > 0]
        if len(target_ids) > 0:
            counter = Counter(target_ids)
            dominant_id, dom_count = counter.most_common(1)[0]
            correctly_associated += dom_count
            id_switches += (len(target_ids) - dom_count)

            c = colors[idx % len(colors)]
            plt.plot(track_points[:, 0], track_points[:, 1],
                     color=c, linewidth=2.5, marker='o', markersize=6,
                     markeredgecolor='k',
                     label=f'Emerged Track (ID: {dominant_id})')

    accuracy = (correctly_associated / total_targets) * 100
    print(f"总计提取出 {len(trajectories)} 条有效航迹")
    print(f"关联准确率: {accuracy:.2f}% | 身份交换: {id_switches} 次")

    plt.title('Tensor Voting Association vs Ground Truth')
    plt.xlabel('Space X')
    plt.ylabel('Space Y')
    plt.grid(True, linestyle=':', alpha=0.6)

    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys(), loc='best')
    plt.show()


if __name__ == "__main__":
    raw_data, total_targets, truth_tracks = generate_simple_scenario(steps=40)

    trajectories, saliency = tensor_voting_association(
        raw_data,
        sigma=5.0,
        c_penalty=40.0,
        saliency_th=0.8
    )

    evaluate_and_plot(raw_data, trajectories, saliency, total_targets, truth_tracks)