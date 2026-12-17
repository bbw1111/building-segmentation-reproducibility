import argparse,sys,json,csv,time,hashlib,shutil
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models
from torchvision.transforms.functional import to_tensor
# -*- coding: utf-8 -*-
"""X0DecoderNet — X0-decoder 网络定义（多尺度语义解码，无结构支路/无辅助头）
来源: paper_freeze_v4_final_20261004/10_SCRIPTS/evaluation/x0decoder_seed123_fp32_reeval.py
      （该文件声明与 notebook1e08039185.ipynb 中 X0DecoderNet 逐字一致）
forward: 输入 [B,3,256,256] → 返回单个分割 logits [B,2,256,256]（无 tuple）"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvmodels


def conv_bn_relu(cin, cout, kernel_size, padding):
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel_size=kernel_size, padding=padding, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class X0DecoderNet(nn.Module):
    """与 notebook1e08039185.ipynb 中 X0DecoderNet 逐字一致的重建"""

    def __init__(self, use_imagenet_weights=False):
        super().__init__()
        resnet = tvmodels.resnet18(weights=None)
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.lat4 = conv_bn_relu(512, 64, kernel_size=1, padding=0)
        self.lat3 = conv_bn_relu(256, 64, kernel_size=1, padding=0)
        self.lat2 = conv_bn_relu(128, 64, kernel_size=1, padding=0)
        self.lat1 = conv_bn_relu(64, 64, kernel_size=1, padding=0)
        self.smooth3 = conv_bn_relu(64, 64, kernel_size=3, padding=1)
        self.smooth2 = conv_bn_relu(64, 64, kernel_size=3, padding=1)
        self.smooth1 = conv_bn_relu(64, 64, kernel_size=3, padding=1)
        self.seg_head = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 2, kernel_size=1),
        )

    @staticmethod
    def upsample_to(x, ref):
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x):
        input_size = x.shape[-2:]
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        c1 = self.layer1(x)
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)
        d4 = self.lat4(c4)
        d3 = self.upsample_to(d4, c3) + self.lat3(c3)
        d3 = self.smooth3(d3)
        d2 = self.upsample_to(d3, c2) + self.lat2(c2)
        d2 = self.smooth2(d2)
        d1 = self.upsample_to(d2, c1) + self.lat1(c1)
        d1 = self.smooth1(d1)
        full_res = F.interpolate(d1, size=input_size, mode="bilinear", align_corners=False)
        return self.seg_head(full_res)

class EdgeBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(inplace=True),
            nn.Conv2d(32,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(inplace=True))
        self.edge_head = nn.Conv2d(32,1,1)
    def forward(self,x):
        f=self.conv(x)
        return f,self.edge_head(f)

class SemanticBranch(nn.Module):
    def __init__(self,pretrained=None):
        super().__init__()
        r=models.resnet18(weights=None)
        if pretrained is not None:r.load_state_dict(pretrained,strict=True)
        self.backbone=nn.Sequential(r.conv1,r.bn1,r.relu,r.maxpool,r.layer1,r.layer2,r.layer3,r.layer4)
        self.smooth=nn.Sequential(nn.Conv2d(512,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(inplace=True))
    def forward(self,x):
        return F.interpolate(self.smooth(self.backbone(x)),size=x.shape[-2:],mode='bilinear',align_corners=False)

class RegionNet(nn.Module):
    def __init__(self,pretrained=None):
        super().__init__()
        self.semantic_branch=SemanticBranch(pretrained)
        self.edge_branch=EdgeBranch()
        self.fusion=nn.Sequential(nn.Conv2d(96,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(inplace=True),nn.Conv2d(64,2,1))
    def forward(self,x):
        f=self.semantic_branch(x);e,a=self.edge_branch(x)
        return self.fusion(torch.cat([f,e],1)),a

class ShallowBackbone(nn.Module):
    def __init__(self,pretrained=None):
        super().__init__()
        r=models.resnet18(weights=None)
        if pretrained is not None:r.load_state_dict(pretrained,strict=True)
        self.conv1,self.bn1,self.relu,self.maxpool=r.conv1,r.bn1,r.relu,r.maxpool
        self.layer1,self.layer2,self.layer3,self.layer4=r.layer1,r.layer2,r.layer3,r.layer4
        self.smooth=nn.Sequential(nn.Conv2d(512,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(inplace=True))
        self.shallow_adapter=nn.Sequential(nn.Conv2d(64,32,1),nn.BatchNorm2d(32),nn.ReLU(inplace=True),
                                           nn.Conv2d(32,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(inplace=True))
        self.edge_head=nn.Conv2d(32,1,1)
    def forward(self,x):
        s=self.relu(self.bn1(self.conv1(x)))
        z=self.layer4(self.layer3(self.layer2(self.layer1(self.maxpool(s)))))
        f=F.interpolate(self.smooth(z),size=x.shape[-2:],mode='bilinear',align_corners=False)
        d=F.interpolate(self.shallow_adapter(s),size=x.shape[-2:],mode='bilinear',align_corners=False)
        return f,d,self.edge_head(d)

class ShallowNet(nn.Module):
    def __init__(self,pretrained=None):
        super().__init__()
        self.backbone=ShallowBackbone(pretrained)
        self.fuse=nn.Sequential(nn.Conv2d(96,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(inplace=True))
        self.classifier=nn.Conv2d(64,2,1)
    def forward(self,x):
        f,d,a=self.backbone(x)
        return self.classifier(self.fuse(torch.cat([f,d],1))),a


class X0(nn.Module):
    def __init__(self):
        super().__init__()
        self.semantic_branch=SemanticBranch()
        self.fusion=nn.Sequential(nn.Conv2d(64,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(inplace=True),nn.Conv2d(64,2,1))
    def forward(self,x):
        return self.fusion(self.semantic_branch(x))
def pairs(root,split):
    def index(kind):
        paths = sorted(p for p in (root/split/kind).iterdir()
                       if p.suffix.lower() in {'.tif','.tiff','.png','.jpg','.jpeg'})
        d = {p.stem:p for p in paths}
        if len(d)!=len(paths): raise RuntimeError('存在重复样本名')
        return d
    im,gt = index('image'),index('label')
    expected = {'train':4736,'val':1036,'test':2416}[split]
    if im.keys()!=gt.keys() or len(im)!=expected:
        raise RuntimeError(f'{split} 配对/数量错误：image={len(im)}, label={len(gt)}, 期望={expected}')
    return [(s,im[s],gt[s]) for s in sorted(im)]

K3 = np.ones((3,3),np.uint8)
K5 = np.ones((5,5),np.uint8)
def boundaries(g,p):
    def band(m):
        m = m*255
        return ((cv2.dilate(m,K3)-cv2.erode(m,K3))>0).astype(np.uint8)
    gb,pb = band(g),band(p)
    bb = (gb&pb).sum()/((gb|pb).sum()+1e-8)
    pr = ((pb==1)&(cv2.dilate(gb,K5)==1)).sum()/(pb.sum()+1e-8)
    re = ((gb==1)&(cv2.dilate(pb,K5)==1)).sum()/(gb.sum()+1e-8)
    bf = 2*pr*re/(pr+re+1e-8)
    def inner(m,d):
        h,w = m.shape
        padded = cv2.copyMakeBorder(m,1,1,1,1,cv2.BORDER_CONSTANT,value=0)
        return m-cv2.erode(padded,K3,iterations=d)[1:h+1,1:w+1]
    std=[]
    for d in (1,7):
        a,b = inner(g,d),inner(p,d)
        union=int((a|b).sum())
        std.append(int((a&b).sum())/union if union else 0.0)
    return float(bf),float(bb),*std


KEYS=['BuildingIoU','F1','BoundaryF1','BBIoU3x3']
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def ck_state(p):
    d=torch.load(p,map_location='cpu',weights_only=True)
    for k in ('state_dict','model','model_state_dict'):
        if k in d and isinstance(d[k],dict):d=d[k];break
    return {k.removeprefix('module.'):v for k,v in d.items()}
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--whu',type=Path,required=True)
    ap.add_argument('--inputs',type=Path,default=Path('/kaggle/input'))
    ap.add_argument('--local-paths',type=Path)
    ap.add_argument('--out',type=Path,default=Path('/kaggle/working/WHU18_DiceA_Test'))
    ap.add_argument('--smoke',type=int,default=0)
    ap.add_argument('--batch',type=int,default=4)
    a=ap.parse_args()
    if not a.smoke and not torch.cuda.is_available():sys.exit('Full run requires a CUDA GPU; use --smoke for CPU verification.')
    if a.smoke:torch.set_num_threads(2)
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    runs=json.loads(Path(__file__).with_name('manifest.json').read_text(encoding='utf8'))
    files=json.loads(a.local_paths.read_text(encoding='utf8')) if a.local_paths else {}
    if not a.local_paths:
        candidates=list(a.inputs.rglob('*.pth'))
        by_name={}
        for p in candidates:by_name.setdefault(p.name,[]).append(p)
        for m in runs:
            matches=[p for p in by_name.get(m['filename'],[]) if sha(p)==m['sha256']]
            if not matches:raise FileNotFoundError(f"{m['run']}: missing exact checkpoint {m['filename']}")
            files[m['run']]=str(matches[0])
    for m in runs:
        if sha(Path(files[m['run']]))!=m['sha256']:raise ValueError('Checkpoint hash mismatch: '+m['run'])
    full=pairs(a.whu,'test')
    data=full[:a.smoke] if a.smoke else full
    a.out.mkdir(parents=True,exist_ok=True)
    results=[]
    for m in runs:
        label=m['model']; ctor={'X0':X0,'X0-decoder':X0DecoderNet,'X2-shallow':ShallowNet}.get(label,RegionNet)
        net=ctor()
        net.load_state_dict(ck_state(Path(files[m['run']])),strict=True)
        net.eval().to(dev)
        out=a.out/(m['run']+'.csv')
        h=hashlib.sha256(); counts=np.zeros(4,np.int64); bsum=np.zeros(2)
        start=time.time()
        with out.open('w',newline='',encoding='utf-8') as f,torch.inference_mode():
            writer=csv.writer(f);writer.writerow(['stem','TP','FP','FN','TN','BoundaryF1','BBIoU3x3','patch_BuildingIoU'])
            for k in range(0,len(data),a.batch):
                group=data[k:k+a.batch]; xx=[]; yy=[]
                for stem,im,gt in group:
                    with Image.open(im) as z: rgb=np.array(z.convert('RGB').resize((256,256),Image.Resampling.BILINEAR),copy=True)
                    with Image.open(gt) as z: g=(np.asarray(z.convert('L').resize((256,256),Image.Resampling.NEAREST))>127).astype(np.uint8)
                    xx.append(to_tensor(rgb)); yy.append(g);h.update(stem.encode()+b'\0'+rgb.tobytes()+g.tobytes())
                logits=net(torch.stack(xx).to(dev))
                if isinstance(logits,(list,tuple)):logits=logits[0]
                for (stem,_,_),p,g in zip(group,logits.argmax(1).cpu().numpy().astype(np.uint8),yy):
                    c=np.bincount((2*g+p).ravel(),minlength=4)[[3,1,2,0]]
                    b=boundaries(g,p)[:2];counts+=c;bsum+=b
                    writer.writerow([stem,*c,*b,int(c[0])/(int(c[:3].sum())+1e-8)])
                if not a.smoke and (k//a.batch+1)%100==0: print(m['run'],min(k+a.batch,len(data)),len(data),flush=True)
        if not a.smoke and h.hexdigest()!='ff98db5a617b48fcdeff6202c2e86706603d7519bb3ed8163fe5464d5c23a8de':raise RuntimeError('WHU resized test fingerprint mismatch')
        tp,fp,fn,tn=map(int,counts); pr=tp/(tp+fp+1e-8); re=tp/(tp+fn+1e-8)
        result=dict(run=m['run'],sha256=m['sha256'],n=len(data),input_sha256=h.hexdigest(),complete=not bool(a.smoke),TP=tp,FP=fp,FN=fn,TN=tn,
                    BuildingIoU=100*tp/(tp+fp+fn+1e-8),mIoU=50*(tp/(tp+fp+fn+1e-8)+tn/(tn+fp+fn+1e-8)),
                    Precision=100*pr,Recall=100*re,F1=100*2*pr*re/(pr+re+1e-8),BoundaryF1=float(100*bsum[0]/len(data)),BBIoU3x3=float(100*bsum[1]/len(data)))
        if not a.smoke:result.update({k+'_delta_vs_archive_pp':result[k]-v for k,v in zip(KEYS,m['archived'])})
        results.append(result)
        (a.out/'summary.json').write_text(json.dumps(dict(device=str(dev),torch=torch.__version__,cuda=torch.version.cuda,all_complete=len(results)==18 and not a.smoke,runs=results),indent=2))
        print(m['run'],'strict OK',len(data),round(time.time()-start,2),'s',flush=True)
        del net
    if not a.smoke:
        with (a.out/'summary.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
        shutil.make_archive(str(a.out),'zip',a.out)
if __name__=='__main__':main()
