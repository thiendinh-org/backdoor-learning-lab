"""Run a single synthetic CPU training batch without GTSRB downloads."""
import torch
from src.experiment import CNN


def main():
    torch.manual_seed(42)
    model = CNN().cpu()
    inputs = torch.rand(4, 3, 32, 32)
    labels = torch.tensor([0, 1, 2, 42])
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters:
        raise RuntimeError('CNN has no trainable parameters')
    before = [p.detach().clone() for p in parameters]
    if inputs.dtype != torch.float32 or inputs.device.type != 'cpu':
        raise RuntimeError('expected float32 CPU inputs')
    if labels.dtype != torch.int64 or labels.device.type != 'cpu':
        raise RuntimeError('expected int64 CPU labels')
    optimizer = torch.optim.Adam(parameters, lr=1e-3)
    optimizer.zero_grad()
    logits = model(inputs)
    if logits.shape != (4, 43) or logits.dtype != torch.float32 or logits.device.type != 'cpu':
        raise RuntimeError('expected float32 CPU logits with shape (4, 43)')
    if not torch.isfinite(logits).all():
        raise RuntimeError('non-finite logits')
    loss = torch.nn.functional.cross_entropy(logits, labels)
    if not torch.isfinite(loss):
        raise RuntimeError('non-finite loss')
    loss.backward()
    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in parameters):
        raise RuntimeError('missing or non-finite trainable gradient')
    optimizer.step()
    if any(not torch.isfinite(p).all() for p in parameters):
        raise RuntimeError('non-finite parameters after optimizer step')
    if not any(not torch.equal(old, p.detach()) for old, p in zip(before, parameters)):
        raise RuntimeError('optimizer did not update any parameter')
    print('PASS: dtype, device, finite gradients and optimizer update')
    print(f'CPU smoke: input={tuple(inputs.shape)}, logits={tuple(logits.shape)}, loss={loss.item():.6f}')


if __name__ == '__main__':
    main()
