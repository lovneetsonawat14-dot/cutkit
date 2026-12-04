import sys, json, numpy as np, torch
from transnetv2_pytorch import TransNetV2
m = TransNetV2(device='cpu'); m.eval()
st = torch.load(m.__class__.__module__ and __import__('os').path.join(__import__('os').path.dirname(__import__('transnetv2_pytorch').__file__), 'transnetv2-pytorch-weights.pth'), map_location='cpu')
m.load_state_dict(st)
with torch.no_grad():
    _, single, allp = m.predict_video(sys.argv[1])
s = single.cpu().numpy() if hasattr(single, 'cpu') else np.asarray(single)
json.dump(dict(single=[round(float(x), 3) for x in s]), open(sys.argv[2], 'w'))
print('frames', len(s), 'boundaries>0.5', int(np.sum((s[1:] > 0.5) & (s[:-1] <= 0.5))))
