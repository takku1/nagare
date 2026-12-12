"""Optional fixed-shape CUDA forward/backward replay; optimizer stays outside.

No precision changes or algorithm approximation. See PyTorch CUDA semantics:
https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs
"""
import torch


class CapturedBackward:
    def __init__(self, model, x, y, warmup=3):
        if next(model.parameters()).device.type != "cuda":
            raise ValueError("CUDA model required")
        self.x, self.y = x.cuda().clone(), y.cuda().clone()
        self.vocab = model.out.out_features
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(warmup):
                model.zero_grad(set_to_none=True)
                loss = self._loss(model)
                loss.backward()
                del loss
        torch.cuda.current_stream().wait_stream(stream)
        model.zero_grad(set_to_none=True)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.loss = self._loss(model)
            self.loss.backward()
        # Graph replay reuses the gradient buffers created during capture. Do not
        # set .grad=None afterward: the external optimizer must keep seeing them.

    def _loss(self, model):
        logits = model.forward_seq(self.x)
        return torch.nn.functional.cross_entropy(logits.reshape(-1, self.vocab),
                                                 self.y.reshape(-1), ignore_index=-100)

    def __call__(self, x, y):
        if x.shape != self.x.shape or y.shape != self.y.shape:
            raise ValueError("Captured training requires fixed batch and sequence shapes")
        self.x.copy_(x)
        self.y.copy_(y)
        self.graph.replay()
        return self.loss
