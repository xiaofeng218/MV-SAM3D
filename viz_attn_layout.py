import numpy as np
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output
import plotly.express as px

# ==========================================
# 1. 加载数据 & 维度检查
# ==========================================
try:
    print("正在加载数据...")
    data = np.load("voxel_attn_data_backpack.npz")
    
    # 基础数据
    coords = data['coords']       # (N, 3)
    weights = data['weights']     # (V, N) -> 注意：现在只是分数，没有坐标了
    
    # 位置数据
    pose_obj = data['pose_obj']   # (V, N, 2) -> (H_norm, W_norm) in Object Crop
    print(pose_obj.shape)
    pos_rgb = data['pos_rgb']     # (V, N, 2) -> (H_norm, W_norm) in Full Image
    
    # 图像/特征图数据
    attn_maps = data['attn_maps'] # (V, N, Ph, Pw)
    masks = data['masks']         # (V, H_img, W_img) -> 每个视角一张 Mask
    
    # 自动获取维度信息
    V_dim = weights.shape[0]
    N_dim = coords.shape[0]
    
    print(f"✅ 成功加载数据:")
    print(f"- V (Views): {V_dim}")
    print(f"- N (Voxels): {N_dim}")
    print(f"- Weights Shape: {weights.shape}")
    print(f"- Attn Maps Shape: {attn_maps.shape}")
    print(f"- Masks Shape: {masks.shape}")

except FileNotFoundError:
    print("⚠️ 警告: 找不到 'voxel_attn_data.npz'，生成随机测试数据用于演示UI...")
    N_dim, V_dim = 1000, 5
    img_size = 256
    patch_size = 16
    
    coords = np.random.rand(N_dim, 3)
    weights = np.random.rand(V_dim, N_dim)
    
    # 随机生成位置 (H, W) 归一化坐标
    pose_obj = np.random.rand(V_dim, N_dim, 2)
    pos_rgb = np.random.rand(V_dim, N_dim, 2)
    
    attn_maps = np.random.rand(V_dim, N_dim, patch_size, patch_size)
    masks = np.random.randint(0, 2, (V_dim, img_size, img_size)) # 0/1 Mask

# ==========================================
# 2. 初始化 Dash App
# ==========================================
app = Dash(__name__)

app.layout = html.Div([
    html.H2("3D Voxel & Multi-View Projection Visualizer", style={'textAlign': 'center', 'font-family': 'Arial'}),
    
    # --- 全局控制面板 ---
    html.Div([
        # 1. View 控制
        html.Div([
            html.Label(f"📸 选择视角 (View Index 0-{V_dim-1}):", style={'fontWeight': 'bold', 'color': '#007bff'}),
            dcc.Slider(
                id='view-slider',
                min=0, max=V_dim - 1, step=1, value=0,
                marks={i: f'{i}' for i in range(V_dim)},
                tooltip={"placement": "bottom", "always_visible": True}
            ),
        ], style={'padding': '10px', 'borderBottom': '1px solid #ddd'}),

        # 2. 模式切换 (新增功能)
        html.Div([
            html.Label("🔄 选择可视化模式:", style={'fontWeight': 'bold', 'color': '#28a745'}),
            dcc.RadioItems(
                id='mode-selector',
                options=[
                    {'label': ' Object Attention (局部注意力 + Pose Obj)', 'value': 'attn'},
                    {'label': ' Full RGB Mask (全图 Mask + Pose RGB)', 'value': 'mask'}
                ],
                value='attn', # 默认模式
                inline=True,
                labelStyle={'margin-right': '20px', 'font-size': '16px'}
            )
        ], style={'padding': '10px', 'borderBottom': '1px solid #ddd'}),

        # 3. 阈值与亮度控制
        html.Div([
            html.Div([
                html.Label("🔍 体素可见性阈值 (Score > Threshold):", style={'fontWeight': 'bold'}),
                dcc.Slider(
                    id='threshold-slider',
                    min=0.0, max=1.0, step=0.01, value=0.3,
                    marks={0: '0', 0.5: '0.5', 1: '1.0'},
                    tooltip={"placement": "bottom", "always_visible": True}
                ),
            ], style={'width': '48%', 'display': 'inline-block'}),
            
            html.Div([
                html.Label("🔥 图像亮度上限 (zmax):", style={'fontWeight': 'bold'}),
                dcc.Slider(
                    id='zmax-slider',
                    min=0.01, max=1.0, step=0.01, value=0.5, # 默认值调大一点适应 mask
                    marks={0: '0', 0.5: '0.5', 1: '1.0'},
                    tooltip={"placement": "bottom", "always_visible": True}
                ),
            ], style={'width': '48%', 'display': 'inline-block', 'float': 'right'}),
        ], style={'padding': '15px 0 0 0'}),
        
    ], style={'backgroundColor': '#f9f9f9', 'borderRadius': '10px', 'margin': '10px', 'padding': '15px', 'boxShadow': '0 2px 5px rgba(0,0,0,0.1)'}),

    # --- 主显示区域 ---
    html.Div([
        # 左侧：3D 散点图
        html.Div([
            dcc.Graph(id='3d-scatter', style={'height': '75vh'})
        ], style={'width': '50%', 'display': 'inline-block', 'verticalAlign': 'top'}),

        # 右侧：2D 图像 (根据模式切换)
        html.Div([
            dcc.Graph(id='2d-visualization', style={'height': '75vh'})
        ], style={'width': '50%', 'display': 'inline-block', 'verticalAlign': 'top'})
    ])
], style={'padding': '20px'})

# ==========================================
# 3. 交互回调逻辑
# ==========================================

# 回调 1: 更新 3D 散点图
@app.callback(
    Output('3d-scatter', 'figure'),
    [Input('threshold-slider', 'value'),
     Input('view-slider', 'value')]
)
def update_3d_scatter(threshold, view_idx):
    # weights shape: (V, N)
    current_scores = weights[view_idx]
    
    # 1. 根据 Score 进行过滤
    mask = current_scores >= threshold
    filtered_coords = coords[mask]
    filtered_scores = current_scores[mask]
    
    # 记录原始索引
    original_indices = np.where(mask)[0]

    # 2. 构造 Hover 文本 (显示对应的分数)
    hover_texts = [
        f"Idx: {idx}<br>Score: {s:.4f}" 
        for idx, s in zip(original_indices, filtered_scores)
    ]

    # 3. 绘图
    fig = go.Figure(data=[
        go.Scatter3d(
            x=filtered_coords[:, 0],
            y=filtered_coords[:, 1],
            z=filtered_coords[:, 2],
            mode='markers',
            marker=dict(
                size=3,
                color=filtered_scores,
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Score", thickness=15),
                cmin=0, cmax=1
            ),
            customdata=original_indices,
            text=hover_texts,
            hoverinfo='text'
        )
    ])

    fig.update_layout(
        title=f"3D Voxel Space (View {view_idx} | Points: {len(filtered_coords)})",
        scene=dict(xaxis_title='X', yaxis_title='Y', zaxis_title='Z', aspectmode='data'),
        margin=dict(l=0, r=0, b=0, t=40),
        uirevision='constant', # 保持相机视角
        clickmode='event+select'
    )
    return fig


# 回调 2: 更新 2D 可视化 (Attn Map 或 Mask)
@app.callback(
    Output('2d-visualization', 'figure'),
    [Input('3d-scatter', 'clickData'),
     Input('zmax-slider', 'value'),
     Input('view-slider', 'value'),
     Input('mode-selector', 'value')] # 新增 mode 输入
)
def update_2d_viz(clickData, zmax_value, view_idx, mode):
    voxel_idx = 0 
    
    # 获取选中的体素 ID
    if clickData and 'points' in clickData:
        point = clickData['points'][0]
        if 'customdata' in point:
            voxel_idx = point['customdata']
        else:
            voxel_idx = point.get('pointNumber', 0)
    
    voxel_idx = int(voxel_idx)
    
    # 初始化变量
    bg_image = None
    center_norm_h = 0.0
    center_norm_w = 0.0
    title_text = ""
    
    # ================= 模式分支逻辑 =================
    if mode == 'attn':
        # --- 模式 A: Object Attention ---
        # 背景: 当前体素的 Attention Map (Ph, Pw)
        bg_image = attn_maps[view_idx, voxel_idx]
        
        # 坐标: 在 Object Crop 上的位置
        # pose_obj shape: (V, N, 2) -> [H_norm, W_norm]
        pos = pose_obj[view_idx, voxel_idx]
        center_norm_h, center_norm_w = pos[0], pos[1]
        
        title_text = f"Mode: Object Attention | Voxel {voxel_idx}"
        
    else:
        # --- 模式 B: Full RGB Mask ---
        # 背景: 当前视角的 Mask (H_img, W_img) -> 注意：Mask是全图共享的，不随体素变
        bg_image = masks[view_idx]
        
        # 坐标: 在 Full Image 上的位置
        # pos_rgb shape: (V, N, 2) -> [H_norm, W_norm]
        pos = pos_rgb[view_idx, voxel_idx]
        center_norm_h, center_norm_w = pos[0], pos[1]
        
        title_text = f"Mode: Full RGB Mask | View {view_idx} | Voxel {voxel_idx}"

    # ================= 绘图逻辑 =================
    
    # 1. 计算像素坐标 (用于打点)
    # 图片形状 (H, W)
    img_h, img_w = bg_image.shape
    
    # 归一化 (0-1) -> 像素坐标
    # 注意: x 对应 W (列), y 对应 H (行)
    center_x = center_norm_w * (img_w - 1)
    center_y = center_norm_h * (img_h - 1)
    
    # 2. 绘制背景图
    # 使用 binary 颜色映射显示 Mask，使用 hot 显示 Attention
    colorscale = 'hot' if mode == 'attn' else 'gray'
    
    fig = px.imshow(
        bg_image,
        color_continuous_scale=colorscale,
        zmin=0, zmax=zmax_value,
        title=f"{title_text} | Pos: ({center_norm_h:.2f}, {center_norm_w:.2f})",
        origin='upper'
    )
    
    # 3. 叠加标记点
    fig.add_trace(
        go.Scatter(
            x=[center_x], 
            y=[center_y],
            mode='markers',
            marker=dict(
                symbol='x',       # 标记形状
                size=15,          # 大小
                color='#00ff00',  # 亮绿色
                line=dict(width=2, color='#00ff00')
            ),
            name='Center',
            hoverinfo='text',
            hovertext=f"Center (H,W):<br>{center_norm_h:.3f}, {center_norm_w:.3f}"
        )
    )
    
    fig.update_layout(
        margin=dict(l=0, r=0, b=0, t=40),
        xaxis=dict(showgrid=False, visible=False), # 隐藏坐标轴刻度让显示更干净
        yaxis=dict(showgrid=False, visible=False),
    )
    
    return fig

# ==========================================
# 4. 运行
# ==========================================
if __name__ == '__main__':
    print("🚀 Dash App 启动中...")
    print("访问地址: http://127.0.0.1:8050")
    app.run(debug=True, port=8050)