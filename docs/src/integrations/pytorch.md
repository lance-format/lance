# PyTorch Integration

Machine learning users can use `lance.torch.data.LanceDataset`, a
subclass of `torch.utils.data.IterableDataset`, that to use
Lance data directly PyTorch training and inference loops.

It starts with creating a ML dataset for training. With the [HuggingFace integration](huggingface/index.md),
it takes just one line of Python to convert a HuggingFace dataset to a Lance dataset.

```python
import datasets # pip install datasets
import lance

hf_ds = datasets.load_dataset(
    "poloclub/diffusiondb",
    split="train",
    # name="2m_first_1k",  # for a smaller subset of the dataset
)
lance.write_dataset(hf_ds, "diffusiondb_train.lance")
```

Then, you can use the Lance dataset in PyTorch training and inference loops.

Note:

1. the PyTorch dataset automatically convert data into `torch.Tensor`

2. lance is not fork-safe. If you are using multiprocessing, use spawn instead.
The safe dataloader uses the spawning method.

## UnSafe Dataloader

```python
import torch
import lance.torch.data

# Load lance dataset into a PyTorch IterableDataset.
# with only columns "image" and "prompt".
dataset = lance.torch.data.LanceDataset(
    "diffusiondb_train.lance",
    columns=["image", "prompt"],
    batch_size=128,
    batch_readahead=8,  # Control multi-threading reads.
)

# Create a PyTorch DataLoader
dataloader = torch.utils.data.DataLoader(dataset)

# Inference loop
for batch in dataloader:
    inputs, targets = batch["prompt"], batch["image"]
    outputs = model(inputs)
    ...
```

## Safe Dataloader

```python
from lance.torch.data import SafeLanceDataset, get_safe_loader

dataset = SafeLanceDataset(temp_lance_dataset)
# use spawn method to avoid fork-safe issue
loader = get_safe_loader(
    dataset,
    num_workers=2,
    batch_size=16,
    drop_last=False,
)

total_samples = 0
for batch in loader:
    total_samples += batch["id"].shape[0]
```

By default, `LanceDataset` divides fragments among distributed ranks and
DataLoader workers. To control sampling explicitly, pass a sampler from
`lance.sampler`. This example selects the second of eight shards.

```python
from lance.sampler import ShardedFragmentSampler
from lance.torch.data import LanceDataset

# Load lance dataset into a PyTorch IterableDataset.
# with only columns "image" and "prompt".
dataset = LanceDataset(
    "diffusiondb_train.lance",
    columns=["image", "prompt"],
    batch_size=128,
    batch_readahead=8,  # Control multi-threading reads.
    sampler=ShardedFragmentSampler(
        rank=1,  # Rank of the current process
        world_size=8,  # Total number of processes
    ),
)
```

Available samplers:

- `lance.sampler.ShardedFragmentSampler`
- `lance.sampler.ShardedBatchSampler`

Use `samples=N` to limit a single-shard scan to a sample of the dataset.
It cannot be combined with an explicit sampler. When automatic sharding is
enabled for multiple ranks or DataLoader workers, a budget that covers the
entire dataset uses the existing shard assignment. Smaller budgets raise an error rather than sampling the full dataset
independently on every worker. Omit `samples` for a sharded full scan, or use a
single rank without multiple DataLoader workers for a partial sample.
On a single shard without an explicit loader filter, sampling honors the dataset's
saved filter, fragment selection, and scan window. Partial sampling scans this
view once and buffers a number of rows proportional to the sample size.
The sharded full-scan fallback expects a plain Lance dataset without saved
default scan options; pass the desired columns and filter to `LanceDataset`.

!!! note
    Ranks must run the same number of batches, because a rank that runs out first stops
    joining collective calls such as all-reduce and the others wait until the process group
    times out. `ShardedFragmentSampler` gives each rank whole fragments, so tables built by
    appends can have very uneven fragments and rank batch counts. `ShardedBatchSampler` is
    closer, but one rank can still get an extra batch. Pass `even_batches=False` to
    `ShardedBatchSampler` to drop at most `world_size - 1` trailing batches per epoch so every
    rank yields the same count. This option does not support filtered reads.

## Using multiple workers with a sharded sampler

If you pass a `ShardedFragmentSampler`, `ShardedBatchSampler` or
`ShardedFixedBatchSampler` explicitly, each worker reads the same rank's
shard. With two workers each row appears twice unless you partition the
work yourself. When you pass a `LanceDataset` directly to the DataLoader,
worker 0 warns once each time the workers start. With
`persistent_workers=False`, this can happen every epoch. The check skips
wrappers and subclasses. You can ignore the warning if you already split
rows by worker.

To keep loading in parallel, assign a distinct sampler to each worker in
`worker_init_fn`. Define the function at module scope so spawned workers can
import it. Alternatively, set `num_workers=0` to use the original sampler
in the training process.

```python
from functools import partial

from torch.utils.data import DataLoader, get_worker_info

from lance.sampler import ShardedFragmentSampler
from lance.torch.data import LanceDataset


def init_worker(worker_id, *, rank, world_size):
    worker = get_worker_info()
    worker.dataset.sampler = ShardedFragmentSampler(
        rank=worker_id * world_size + rank,
        world_size=worker.num_workers * world_size,
    )


if __name__ == "__main__":
    rank, world_size = 0, 2  # Use the training process's rank and world size.
    dataset = LanceDataset("train.lance", batch_size=4)
    loader = DataLoader(
        dataset,
        batch_size=None,
        num_workers=2,
        multiprocessing_context="spawn",
        worker_init_fn=partial(init_worker, rank=rank, world_size=world_size),
    )
    for batch in loader:
        print(batch)
```

Use the same worker count on every rank. For batch sharding, replace
`ShardedFragmentSampler` with `ShardedBatchSampler` in both the import and
the initializer. This example creates a new sampler in each worker, so
calling `set_epoch()` on a sampler in the parent will not update it.

!!! warning

    For multiprocessing you should probably not use fork as lance is
    multi-threaded internally and fork and multi-thread do not work well.
    Refer to [this discussion](https://discuss.python.org/t/concerns-regarding-deprecation-of-fork-with-alive-threads/33555). 