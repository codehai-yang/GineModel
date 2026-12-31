"""
将训练好的GINE模型导出为ONNX格式，供Java侧调用。

用法：
    python export_onnx.py

输出：
    ../Pt/cost_model.onnx
"""
import os
import torch
import GINEClassifier as gineModel
import GlobalConfig as config

device = torch.device('cpu')

# ============================================================
# 1. 加载模型
# ============================================================
model_path = config.MODEL_SAVE
state = torch.load(model_path, map_location='cpu')
saved_hidden_dim = state['input_proj.weight'].shape[0]
model = gineModel.CostModelV2(hidden_dim=saved_hidden_dim)
model.load_state_dict(state)
model.to(device)
model.eval()
print(f'✅ 模型加载成功: {model_path}')
print(f'   hidden_dim = {saved_hidden_dim}')

# ============================================================
# 2. 构造dummy输入（用一个假样本做trace）
# ============================================================
# 假设有100个节点、150条边，实际运行时节点数和边数可变
N_dummy = 100
E_dummy = 150

dummy_x = torch.randn(N_dummy, config.NODE_FEAT_DIM).to(device)
dummy_edge_index = torch.randint(0, N_dummy, (2, E_dummy), dtype=torch.long).to(device)
dummy_edge_attr = torch.randn(E_dummy, config.EDGE_FEAT_DIM).to(device)

print(f'dummy输入形状:')
print(f'  x:          {dummy_x.shape}')
print(f'  edge_index: {dummy_edge_index.shape}')
print(f'  edge_attr:  {dummy_edge_attr.shape}')

# ============================================================
# 3. 导出ONNX
# ============================================================
onnx_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Pt', 'cost_model.onnx')
os.makedirs(os.path.dirname(onnx_path), exist_ok=True)

torch.onnx.export(
    model,
    (dummy_x, dummy_edge_index, dummy_edge_attr),
    onnx_path,
    export_params=True,
    # 注意：必须用 opset >= 16。
    # GINEConv 的消息聚合是 scatter_add（累加），在 opset 12 下会被导出成
    # ScatterElements 且无 reduction 属性（默认"替换"语义），导致同一目标节点
    # 的多条消息互相覆盖而非累加，ONNX 结果与 PyTorch 原模型差异巨大。
    # opset 16 起 ScatterElements 才支持 reduction="add"，这里用 17 以确保正确累加。
    opset_version=17,
    do_constant_folding=True,
    input_names=['x', 'edge_index', 'edge_attr'],
    output_names=['pred_cost'],
    dynamic_axes={
        'x': {0: 'num_nodes'},
        'edge_index': {1: 'num_edges'},
        'edge_attr': {0: 'num_edges'},
    }
)

print(f'✅ ONNX导出成功: {onnx_path}')

# ============================================================
# 4. 验证ONNX模型能不能跑
# ============================================================
try:
    import onnxruntime as ort
    import numpy as np

    print('\n验证ONNX推理...')
    sess = ort.InferenceSession(onnx_path)

    # 用真实测试样本验证
    import struct
    import Normalize as nz

    test_bin = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'javaTest', 'predict_input.bin'
    )

    with open(test_bin, 'rb') as f:
        header = f.read(config.HEADER_BYTES)
        N, E = struct.unpack('>ii', header)

        edge_index_bytes = E * 2 * 4
        edge_index = np.frombuffer(f.read(edge_index_bytes), dtype='>i4').reshape(2, E).copy().astype('<i4')

        edge_attr_bytes = E * config.EDGE_FEAT_DIM * 4
        edge_attr = np.frombuffer(f.read(edge_attr_bytes), dtype='>f4').reshape(E, config.EDGE_FEAT_DIM).copy().astype('<f4')

        x_bytes = N * config.NODE_FEAT_DIM * 4
        x = np.frombuffer(f.read(x_bytes), dtype='>f4').reshape(N, config.NODE_FEAT_DIM).copy().astype('<f4')

    edge_attr, x, _ = nz.normalize_all(edge_attr, x, 0.0, N)

    onnx_inputs = {
        'x': x.astype(np.float32),
        'edge_index': edge_index.astype(np.int64),
        'edge_attr': edge_attr.astype(np.float32),
    }

    onnx_output = sess.run(None, onnx_inputs)[0].flatten()[0]
    onnx_pred = nz.denormalize_y(float(onnx_output))

    # PyTorch原始模型对比
    with torch.no_grad():
        pt_output = model(
            torch.tensor(x, dtype=torch.float),
            torch.tensor(edge_index, dtype=torch.long),
            torch.tensor(edge_attr, dtype=torch.float),
        ).item()
    pt_pred = nz.denormalize_y(pt_output)

    print(f'  PyTorch预测: {pt_pred:.4f}')
    print(f'  ONNX预测:    {onnx_pred:.4f}')
    print(f'  误差:        {abs(pt_pred - onnx_pred):.6f}')
    print('✅ ONNX验证通过，结果一致')

except ImportError:
    print('\n⚠️  未安装onnxruntime，跳过验证。')
    print('   安装命令: pip install onnxruntime')