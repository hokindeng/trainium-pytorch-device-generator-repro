# torch.Generator(device="neuron") can be created, but every sampling call rejects it

**Area:** random numbers · API · **Status:** reproduces on torch-neuronx 2.14.3.1 with neuronx-cc 2.29 (December 2026) · **Run time:** under a minute

`torch.Generator(device="neuron")` is constructed without an error, and then `randn`, `rand`, `randperm`, `randint` and `normal_` all raise `Expected a 'cpu' device type for generator but found 'neuron'` when it is passed to them. Code written for CUDA commonly does `torch.Generator(device=x.device)`, so this is the first failure several libraries hit on the device.

## Expected

Either the generator works for sampling on the device, or the constructor raises with a message that says device generators are not supported.

## Why it matters

Device-agnostic code written for CUDA does `torch.Generator(device=x.device)`. On Trainium the constructor succeeds and the first sampling call fails, far from the line that needs changing.

## Run

Needs a Trainium instance with the Neuron PyTorch packages (we used the DLAMI environment `aws_neuronx_venv_torch_neuronx_2_14_3_1`); uses one NeuronCore. No dataset and no library other than `torch` and `torch-neuronx`.

```bash
python run.py
```

Every run ends with a `RESULT:` line. To pick a core: `NEURON_RT_VISIBLE_CORES=3 python run.py`.

Files: `run.py` (creates the generator and passes it to five sampling functions).

## Output on trn2

```
$ python run.py
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
torch.Generator(device='neuron'): created
randn: RuntimeError: Expected a 'cpu' device type for generator but found 'neuron'
rand: RuntimeError: Expected a 'cpu' device type for generator but found 'neuron'
randperm: RuntimeError: Expected a 'cpu' generator device but found 'neuron'
randint: RuntimeError: Expected a 'cpu' device type for generator but found 'neuron'
normal_: RuntimeError: Expected a 'cpu' device type for generator but found 'neuron'
RESULT: BUG REPRODUCED (5 call(s) raised)
```

Same text as a file: [`results/trn2_output.txt`](results/trn2_output.txt).

## Environment

```
torch-neuronx             : 2.14.3.1.5+b3b0a82
torch                     : 2.14.0+cpu
neuronx-cc                : 2.29.40821.0+49bd17bc
nki                       : 0.8.1+48175565016.gc1567cff
Neuron driver             : 2.32.27.0
aws-neuronx-runtime-lib   : 2.36.47.0-16ab5d80c
aws-neuronx-collectives   : 2.36.15.0-8875d385c
aws-neuronx-tools         : 2.34.58.0-e55ceef94
instance type             : trn2.48xlarge
logical NeuronCore config : 2
device usable from torch  : yes
OS                        : Linux-7.0.0-1021-aws-x86_64-with-glibc2.39
Python                    : 3.12.3
```

(`python -m torch_neuronx.collect_env`, Neuron DLAMI venv `aws_neuronx_venv_torch_neuronx_2_14_3_1`.)

## Context

Found while adding Trainium support (native PyTorch backend) to [stable-pretraining](https://github.com/galilai-group/stable-pretraining), a self-supervised learning library, by comparing every method with CPU on identical weights, inputs and random draws. Reported to the AWS Neuron team as [aws-neuron/torch-neuronx#1078](https://github.com/aws-neuron/torch-neuronx/issues/1078).

Author: Hokin Deng · License: Apache-2.0
