import numpy as np
class HybridController:
    """LSTM forecast + learned selector + four low-level experts."""
    def __init__(self,fixed,webster,sotl,sac,meta,lstm,history=12):
        self.experts=[fixed,webster,sotl,sac]; self.meta=meta; self.lstm=lstm; self.history=history; self.buffer=[]; self.last_controller=None
    def reset(self): self.buffer=[]; self.last_controller=None
    def _context(self,vec):
        self.buffer.append(vec.copy()); self.buffer=self.buffer[-self.history:]
        x=np.stack(self.buffer)
        if len(self.buffer)<self.history: x=np.pad(x,((self.history-len(self.buffer),0),(0,0)),mode='edge')
        return x
    def act(self,vec,rule_obs):
        import torch
        seq=self._context(vec)
        with torch.no_grad(): pred=self.lstm(torch.tensor(seq,dtype=torch.float32).unsqueeze(0)).cpu().numpy()[0]
        meta_state=np.concatenate([vec,pred]).astype(np.float32)
        idx=self.meta.act(meta_state,deterministic=True); self.last_controller=self.experts[idx].name
        if idx==3: return self.experts[idx].act(vec)
        return self.experts[idx].act(rule_obs)
