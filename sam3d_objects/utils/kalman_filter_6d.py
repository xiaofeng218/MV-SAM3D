import torch
import plotly.graph_objects as go
from scipy.spatial.transform import Rotation as R
import numpy as np

class KalmanFilterTorch:
    """
    封装后的 6DOF 位姿滤波器
    内部维护状态 mean 和协方差 covariance
    """
    def __init__(self, device='cpu', measurement_noise_scale=1.0):
        self.device = device
        self.dt = 1.0
        self.base_noise_scale = measurement_noise_scale
        
        self.mean = None
        self.covariance = None
        self.is_initialized = False

        self.I13 = torch.eye(13, device=device)
        self.H = torch.zeros((7, 13), device=device)
        self.H[0:7, 0:7] = torch.eye(7, device=device)

        # 过程噪声权重 (Q)
        self.std_weights = torch.tensor([
            0.1, 0.1, 0.1,        # p
            0.05, 0.05, 0.05, 0.05, # q
            0.1, 0.1, 0.1,        # v
            0.05, 0.05, 0.05      # w
        ], device=device)

        # 卡方检验阈值 (自由度为7，置信度95%)
        self.chi2_threshold = 14.067

    def initiate(self, t, q):
        """初始化跟踪器位姿"""
        assert t.numel() == 3 and t.shape[-1] == 3
        assert q.numel() == 4 and q.shape[-1] == 4
        t = t.reshape(-1)
        q = q.reshape(-1)

        self.mean = torch.zeros(13, device=self.device)
        self.mean[0:3] = t.to(self.device)
        self.mean[3:7] = q.to(self.device) / torch.norm(q)
        
        # 初始不确定性 (P 矩阵)
        std = torch.tensor([0.1]*3 + [0.05]*4 + [0.5]*6, device=self.device)
        self.covariance = torch.diag(std**2)
        self.is_initialized = True

    def predict(self):
        """预测下一帧位姿 (更新内部 mean 和 covariance)"""
        if not self.is_initialized:
            raise RuntimeError("Filter not initialized. Call initiate() first.")

        p, q, v, w = self.mean[0:3], self.mean[3:7], self.mean[7:10], self.mean[10:13]

        # 1. 均值预测
        p_new = p + v * self.dt
        delta_q = self._rotvec_to_quat(w * self.dt)
        q_new = self._quat_multiply(q, delta_q)
        q_new = q_new / torch.norm(q_new)

        self.mean = torch.cat([p_new, q_new, v, w])

        # 2. 协方差预测
        F = torch.eye(13, device=self.device)
        F[0:3, 7:10] = torch.eye(3, device=self.device) * self.dt
        
        Q = torch.diag(self.std_weights**2)
        self.covariance = F @ self.covariance @ F.T + Q

    def update(self, t_meas, q_meas, fitness_score=0.0):
        """
        fitness_score: 观测的误差指标，如MSE，数值越大代表对齐越不可信
        """
        if not self.is_initialized: return

        assert t_meas.numel() == 3 and t_meas.shape[-1] == 3
        assert q_meas.numel() == 4 and q_meas.shape[-1] == 4
        t_meas = t_meas.reshape(-1)
        q_meas = q_meas.reshape(-1)

        # 1. 计算动态噪声缩放因子
        # 假设 fitness_score 超过 0.02 就要开始增加不信任度
        # 使用指数增长：当误差增加时，迅速增大 R
        adaptive_factor = torch.exp(torch.tensor(20.0 * max(0, fitness_score - 0.02), device=self.device))
        current_R_scale = self.base_noise_scale * adaptive_factor

        z = torch.cat([t_meas.to(self.device), q_meas.to(self.device)])
        R_mat = torch.diag((self.std_weights[0:7] * current_R_scale)**2)
        z_pred = self.H @ self.mean
        
        # 2. 计算创新值和协方差 S
        innovation = z - z_pred
        if torch.dot(self.mean[3:7], z[3:7]) < 0:
            innovation[3:7] = -z[3:7] - self.mean[3:7]
            
        S = self.H @ self.covariance @ self.H.T + R_mat
        S_inv = torch.linalg.inv(S)

        # 3. [进阶] 卡方门限检测 (Gating)
        # 计算马氏距离：d^2 = inn^T * S^-1 * inn
        mahalanobis_dist_sq = innovation @ S_inv @ innovation
        if mahalanobis_dist_sq > self.chi2_threshold:
            # 如果偏差过大，认为这是一个严重跳变点，拒绝更新，仅靠预测维持
            # print(f"Warning: Outlier detected (dist^2={mahalanobis_dist_sq:.2f}), skipping update.")
            return

        # 4. 执行标准更新
        K = self.covariance @ self.H.T @ S_inv
        self.mean = self.mean + K @ innovation
        self.mean[3:7] = self.mean[3:7] / torch.norm(self.mean[3:7])
        self.covariance = (self.I13 - K @ self.H) @ self.covariance

    @property
    def current_pose(self):
        """获取当前平滑后的位姿 (t, q)"""
        if self.mean is None: return None, None
        return self.mean[0:3], self.mean[3:7]

    def _quat_multiply(self, q1, q2):
        # 解构顺序改为 w, x, y, z
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2

        return torch.stack([
            w1*w2 - x1*x2 - y1*y2 - z1*z2,  # 新的 w
            w1*x2 + x1*w2 + y1*z2 - z1*y2,  # 新的 x
            w1*y2 - x1*z2 + y1*w2 + z1*x2,  # 新的 y
            w1*z2 + x1*y2 - y1*x2 + z1*w2   # 新的 z
        ])

    def _rotvec_to_quat(self, rotvec):
        angle = torch.norm(rotvec)
        if angle < 1e-6:
            # 返回单位四元数 [1, 0, 0, 0]
            return torch.tensor([1., 0., 0., 0.], device=self.device)
        
        axis = rotvec / angle
        # 将 cos (实部) 放在 cat 的第一个位置
        return torch.cat([
            torch.cos(angle / 2).unsqueeze(0), 
            axis * torch.sin(angle / 2)
        ])

# ==========================================
# 2. 改进后的 Plotly 可视化辅助函数 (已修改为 Scalar-first 适配)
# ==========================================
def get_pose_axes_traces(t_np, q_np, scale=0.5, line_width=4, opacity=1.0, name_suffix=""):
    """
    q_np: 期望输入为 [w, x, y, z]
    """
    # 【修改点 1】Scipy 默认是 [x, y, z, w]，所以需要把 w 从索引 0 挪到 3
    q_scipy = q_np[[1, 2, 3, 0]] 
    rot_mat = R.from_quat(q_scipy).as_matrix()
    
    x_end = t_np + rot_mat[:, 0] * scale
    y_end = t_np + rot_mat[:, 1] * scale
    z_end = t_np + rot_mat[:, 2] * scale
    
    traces = []
    c_x = f'rgba(255, 0, 0, {opacity})'
    c_y = f'rgba(0, 255, 0, {opacity})'
    c_z = f'rgba(0, 0, 255, {opacity})'

    traces.append(go.Scatter3d(x=[t_np[0], x_end[0]], y=[t_np[1], x_end[1]], z=[t_np[2], x_end[2]],
                               mode='lines', line=dict(color=c_x, width=line_width), 
                               name=f"X{name_suffix}", showlegend=False, hoverinfo='name'))
    traces.append(go.Scatter3d(x=[t_np[0], y_end[0]], y=[t_np[1], y_end[1]], z=[t_np[2], y_end[2]],
                               mode='lines', line=dict(color=c_y, width=line_width), 
                               name=f"Y{name_suffix}", showlegend=False, hoverinfo='name'))
    traces.append(go.Scatter3d(x=[t_np[0], z_end[0]], y=[t_np[1], z_end[1]], z=[t_np[2], z_end[2]],
                               mode='lines', line=dict(color=c_z, width=line_width), 
                               name=f"Z{name_suffix}", showlegend=False, hoverinfo='name'))
    return traces

def visualize_results_to_html(hist_meas, hist_est, filename="pose_tracking_comparison.html"):
    fig = go.Figure()

    # 1. 绘制测量的位置轨迹
    meas_t = np.array([h['t'] for h in hist_meas])
    fig.add_trace(go.Scatter3d(
        x=meas_t[:,0], y=meas_t[:,1], z=meas_t[:,2],
        mode='markers', marker=dict(size=4, color='red', opacity=0.3),
        name='Measured Position (Noisy)'
    ))

    # 2. 绘制滤波后的位置轨迹
    est_t = np.array([h['t'] for h in hist_est])
    fig.add_trace(go.Scatter3d(
        x=est_t[:,0], y=est_t[:,1], z=est_t[:,2],
        mode='lines+markers', marker=dict(size=5, color='blue', opacity=0.8), 
        line=dict(color='blue', width=4),
        name='Smoothed Position (KF)'
    ))

    # 3. 添加姿态坐标轴对比
    step = 3 
    for i, (h_meas, h_est) in enumerate(zip(hist_meas, hist_est)):
        if i % step == 0:
            fig.add_traces(get_pose_axes_traces(
                h_meas['t'], h_meas['q'], 
                scale=0.5, line_width=2, opacity=0.4, name_suffix=" (Meas)"
            ))
            fig.add_traces(get_pose_axes_traces(
                h_est['t'], h_est['q'], 
                scale=0.7, line_width=6, opacity=1.0, name_suffix=" (Est)"
            ))

    fig.update_layout(
        title="6DOF Tracking Comparison (Scalar-first Quaternions)",
        scene=dict(
            xaxis_title='X (m)', yaxis_title='Y (m)', zaxis_title='Z (m)',
            aspectmode='data',
            camera=dict(eye=dict(x=-1.5, y=-1.5, z=0.5))
        ),
        margin=dict(r=0, l=0, b=0, t=50),
        legend=dict(yanchor="top", y=0.95, xanchor="left", x=0.05, bgcolor="rgba(255,255,255,0.5)")
    )

    print(f"Saving visualization to {filename}...")
    fig.write_html(filename, include_plotlyjs='cdn', full_html=True, auto_open=True)

# ==========================================
# 3. 数据生成与测试循环 (已修改为 Scalar-first 适配)
# ==========================================
def run_and_visualize():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Running on: {device}")
    
    # 假设你已经定义了适配 Scalar-first 的 KalmanFilterTorch
    kf = KalmanFilterTorch(device=device, measurement_noise_scale=4.0)

    # 【修改点 2】初始化值改为 [w, x, y, z] -> [1, 0, 0, 0]
    t_init = torch.tensor([0., 0., 0.], device=device)
    q_init = torch.tensor([1., 0., 0., 0.], device=device)
    kf.initiate(t_init, q_init)

    history_meas = []
    history_est = []

    num_frames = 40
    print(f"Simulating {num_frames} frames...")
    
    for i in range(1, num_frames + 1):
        kf.predict()
        
        # --- 模拟真实运动 ---
        t_true = torch.tensor([float(i) * 0.3, float(i) * 0.1, 0.], device=device)
        
        angle_z = np.deg2rad(i * 8.0)
        angle_x = np.deg2rad(np.sin(i / 5.0) * 20.0)
        rot_true = R.from_euler('zx', [angle_z, angle_x])
        
        # 【修改点 3】Scipy 生成的是 [x, y, z, w]，手动转为 [w, x, y, z]
        q_true_last = rot_true.as_quat()
        q_true_first = q_true_last[[3, 0, 1, 2]]
        q_true = torch.tensor(q_true_first, dtype=torch.float32, device=device)

        # --- 加入噪声 ---
        noise_t = torch.randn(3, device=device) * 0.15
        noise_q_vec = torch.randn(4, device=device) * 0.15 
        
        t_obs = t_true + noise_t
        q_obs = q_true + noise_q_vec # 此时 q_true 已经是 scalar-first，noise 随机分布无所谓
        q_obs = q_obs / torch.norm(q_obs)
        
        history_meas.append({
            't': t_obs.cpu().numpy(),
            'q': q_obs.cpu().numpy()
        })
        
        kf.update(t_obs, q_obs)

        smooth_t, smooth_q = kf.current_pose
        history_est.append({
            't': smooth_t.cpu().numpy(),
            'q': smooth_q.cpu().numpy()
        })
        
        if i % 10 == 0:
            print(f"Frame {i}/{num_frames} processed.")

    print("Simulation finished. Generating comparison plot...")
    visualize_results_to_html(history_meas, history_est)

if __name__ == "__main__":
    run_and_visualize() 