# Creating a Self-Driving Dataset using Lance

Multi-modal self-driving datasets like nuScenes combine camera images, LiDAR point clouds, radar, and annotations. Lance can store these modalities efficiently in one dataset with fast random access and versioning.

This example shows how to convert the nuScenes dataset into a Lance dataset. We assume you have downloaded the [nuScenes full or mini dataset](https://www.nuscenes.org/download) and installed the [nuscenes-devkit](https://github.com/nutonomy/nuscenes-devkit).

```bash
pip install nuscenes-devkit
```

## Imports and Setup

```python
import os
import lance
from lance import blob_array, blob_field
import pyarrow as pa
from nuscenes.nuscenes import NuScenes

NUSCENES_ROOT = '/path/to/nuscenes'
NUSCENES_VERSION = 'v1.0-mini'
```

## Loading and Processing

We iterate over nuScenes samples and collect the front camera image and top LiDAR point cloud for each sample. The bytes are stored in Lance Blob v2 columns for efficient lazy random access.

Define the schema with `blob_field` for each binary payload.

```python
schema = pa.schema([
    pa.field('token', pa.string()),
    pa.field('timestamp', pa.int64()),
    blob_field('image_front'),
    blob_field('lidar_top'),
])
```

Define a batch writer that reads the data and yields RecordBatches.

```python
def process_samples(nusc, batch_size=256):
    tokens, timestamps, images, lidars = [], [], [], []
    for sample in nusc.sample:
        cam_front = nusc.get('sample_data', sample['data']['CAM_FRONT'])
        image_path = os.path.join(NUSCENES_ROOT, cam_front['filename'])
        with open(image_path, 'rb') as f:
            image_bytes = f.read()

        lidar_top = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
        lidar_path = os.path.join(NUSCENES_ROOT, lidar_top['filename'])
        with open(lidar_path, 'rb') as f:
            lidar_bytes = f.read()

        tokens.append(sample['token'])
        timestamps.append(sample['timestamp'])
        images.append(image_bytes)
        lidars.append(lidar_bytes)

        if len(tokens) == batch_size:
            yield pa.RecordBatch.from_arrays(
                [
                    pa.array(tokens, type=pa.string()),
                    pa.array(timestamps, type=pa.int64()),
                    blob_array(images),
                    blob_array(lidars),
                ],
                schema=schema,
            )
            tokens, timestamps, images, lidars = [], [], [], []

    if tokens:
        yield pa.RecordBatch.from_arrays(
            [
                pa.array(tokens, type=pa.string()),
                pa.array(timestamps, type=pa.int64()),
                blob_array(images),
                blob_array(lidars),
            ],
            schema=schema,
        )
```

## Write to Lance

Finally, create a reader from the generator and write the dataset.

```python
nusc = NuScenes(version=NUSCENES_VERSION, dataroot=NUSCENES_ROOT, verbose=True)
reader = pa.RecordBatchReader.from_batches(schema, process_samples(nusc))
lance.write_dataset(
    reader,
    'nuscenes.lance',
    schema=schema,
    data_storage_version='2.2',
)
```

Now `nuscenes.lance` holds camera images and LiDAR point clouds in a single Lance dataset. Open it with `lance.dataset('nuscenes.lance')`.

## Reading the Dataset

The blob columns can be read lazily without copying the full payloads into an Arrow table. Use `read_blobs` to fetch one or more rows by dataset index:

```python
import lance

ds = lance.dataset('nuscenes.lance')
indices = [0]

image_payloads = ds.read_blobs('image_front', indices=indices)
lidar_payloads = ds.read_blobs('lidar_top', indices=indices)

image_bytes = image_payloads[0][1]
lidar_bytes = lidar_payloads[0][1]
```

For batched training, read a batch of indices and decode each sensor payload as needed:

```python
batch_indices = [0, 1, 2]
image_payloads = ds.read_blobs('image_front', indices=batch_indices)
lidar_payloads = ds.read_blobs('lidar_top', indices=batch_indices)

for (row_addr, image), (_, lidar) in zip(image_payloads, lidar_payloads):
    # Decode image bytes and LiDAR bytes for training.
    ...
```

For random access to a single blob column, `take_blobs` returns file-like objects instead of materialized bytes:

```python
import lance

ds = lance.dataset('nuscenes.lance')
image_blob = ds.take_blobs('image_front', indices=[0])[0]
with image_blob as blob_file:
    image_bytes = blob_file.read()
```

For radar or additional cameras, extend the schema with more `blob_field` columns and add the corresponding data to the batches. See the [blob guide](../../guide/blob.md) for more on working with Blob v2 columns.

Note: This example reads each file eagerly into memory. For large-scale conversion, stream bytes in chunks or use the `blob_array` builder with file-like objects to avoid holding full payloads in one batch.

This example is based on nuScenes. For other self-driving data formats (e.g., Waymo Open Dataset), adapt the same pattern.
