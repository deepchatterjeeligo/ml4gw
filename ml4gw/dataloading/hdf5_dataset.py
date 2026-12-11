import math
import warnings
from collections.abc import Iterable, Iterator, Sequence
from contextlib import ExitStack
from functools import cached_property
from pathlib import Path

import h5py
import numpy as np
import torch

from ..types import WaveformTensor


class ContiguousHdf5Warning(Warning):
    pass


def _batches_for_worker(batches_per_epoch: int) -> int:
    worker_info = torch.utils.data.get_worker_info()
    if worker_info is None:
        return batches_per_epoch
    num_batches, remainder = divmod(batches_per_epoch, worker_info.num_workers)
    return num_batches + (worker_info.id < remainder)


class Hdf5TimeSeriesDataset(torch.utils.data.IterableDataset):
    """
    Iterable dataset that samples and loads windows of
    timeseries data uniformly from a set of HDF5 files.
    It is _strongly_ recommended that these files have been
    written using `chunked storage <https://docs.h5py.org/en/stable/high/dataset.html#chunked-storage>`_.
    This has shown to produce increases in read-time speeds
    of over an order of magnitude.

    Args:
        fnames:
            Paths to HDF5 files from which to sample data.
        channels:
            Datasets to read from the indicated files, which
            will be stacked along dim 1 of the generated batches
            during iteration.
        kernel_size:
            Size of the windows to read, in number of samples.
            This will be the size of the last dimension of the
            generated batches.
        batch_size:
            Number of windows to sample at each iteration.
        batches_per_epoch:
            Number of batches to generate during each call
            to ``__iter__``.
        coincident:
            Whether windows for each channel in a given batch
            element should be sampled coincidentally, i.e.
            corresponding to the same time indices from the
            same files, or should be sampled independently.
            For the latter case, users can either specify
            ``False``, which will sample filenames independently
            for each channel, or ``"files"``, which will sample
            windows independently within a given file for each
            channel. The latter setting limits the amount of
            entropy in the effective dataset, but can provide
            over 2x improvement in total throughput.
        num_files_per_batch:
            The number of unique files from which to sample
            batch elements each epoch. If left as ``None``,
            will use all available files. Useful when reading
            from many files is bottlenecking dataloading.
    """  # noqa E501

    def __init__(
        self,
        fnames: Sequence[str],
        channels: Sequence[str],
        kernel_size: int,
        batch_size: int,
        batches_per_epoch: int,
        coincident: bool | str,
        num_files_per_batch: int | None = None,
    ) -> None:
        if not isinstance(coincident, bool) and coincident != "files":
            raise ValueError(
                "coincident must be either a boolean or 'files', "
                f"got unrecognized value {coincident}"
            )

        self.fnames = np.array(fnames)
        self.channels = channels
        self.num_channels = len(channels)
        self.kernel_size = kernel_size
        self.batch_size = batch_size
        self.batches_per_epoch = batches_per_epoch
        self.coincident = coincident
        self.num_files_per_batch = (
            len(fnames) if num_files_per_batch is None else num_files_per_batch
        )
        if self.num_files_per_batch > len(fnames):
            raise ValueError(
                f"Number of files per batch ({self.num_files_per_batch}) "
                f"cannot exceed number of files ({len(fnames)}) "
            )

        self.sizes = {}
        for fname in self.fnames:
            with h5py.File(fname, "r") as f:
                dset = f[channels[0]]
                if dset.chunks is None:
                    warnings.warn(
                        f"File {fname} contains datasets that were generated "
                        "without using chunked storage. This can have "
                        "severe performance impacts at data loading time. "
                        "If you need faster loading, try re-generating "
                        "your dataset with chunked storage turned on.",
                        category=ContiguousHdf5Warning,
                        stacklevel=2,
                    )

                self.sizes[fname] = len(dset)

        total = sum(self.sizes.values())
        self.probs = np.array([i / total for i in self.sizes.values()])

    def __len__(self) -> int:
        return self.batches_per_epoch

    def sample_fnames(self, size) -> np.ndarray:
        # first, randomly select ``self.num_files_per_batch``
        # file indices based on their probabilities
        fname_indices = np.arange(len(self.fnames))
        fname_indices = np.random.choice(
            fname_indices,
            p=self.probs,
            size=(self.num_files_per_batch),
            replace=False,
        )
        # now renormalize the probabilities, and sample
        # the requested size from this subset of files
        probs = self.probs[fname_indices]
        probs /= probs.sum()
        return np.random.choice(
            self.fnames[fname_indices],
            p=probs,
            size=size,
            replace=True,
        )

    def sample_batch(self) -> WaveformTensor:
        """
        Sample a single batch of multichannel timeseries
        """

        # allocate memory up front
        x = np.zeros((self.batch_size, len(self.channels), self.kernel_size))

        # sample filenames, but only loop through each unique
        # filename once to avoid unnecessary I/O overhead
        if self.coincident is not False:
            size = (self.batch_size,)
        else:
            size = (self.batch_size, self.num_channels)
        fnames = self.sample_fnames(size)

        unique_fnames, inv, counts = np.unique(
            fnames, return_inverse=True, return_counts=True
        )
        inv = inv.reshape(-1)
        for i, (fname, count) in enumerate(
            zip(unique_fnames, counts, strict=True)
        ):
            size = self.sizes[fname]
            max_idx = size - self.kernel_size

            # figure out which batch indices should be
            # sampled from the current filename
            indices = np.where(inv == i)[0]

            # when sampling coincidentally either fully
            # or at the file level, all channels will
            # correspond to the same file
            if self.coincident is not False:
                batch_indices = np.repeat(indices, self.num_channels)
                channel_indices = np.arange(self.num_channels)
                channel_indices = np.concatenate([channel_indices] * count)
            else:
                batch_indices = indices // self.num_channels
                channel_indices = indices % self.num_channels

            # if we're sampling fully coincidentally, each
            # channel will be the same in each file
            if self.coincident is True:
                idx = np.random.randint(max_idx, size=count)
                idx = np.repeat(idx, self.num_channels)
            else:
                # otherwise, every channel will be different
                # for the given file
                idx = np.random.randint(max_idx, size=len(batch_indices))

            # open the file and sample a different set of
            # kernels for each batch element it occupies
            with h5py.File(fname, "r") as f:
                for b, c, i in zip(
                    batch_indices, channel_indices, idx, strict=True
                ):
                    x[b, c] = f[self.channels[c]][i : i + self.kernel_size]
        return torch.Tensor(x)

    def __iter__(self) -> WaveformTensor:
        for _ in range(_batches_for_worker(self.batches_per_epoch)):
            yield self.sample_batch()


class Hdf5WaveformLoader(torch.utils.data.IterableDataset):
    """
    Iterable dataset that samples batches of whole waveforms from HDF5
    datasets of shape ``(num_waveforms, waveform_size)``. Each read loads
    a contiguous block of rows, shared across channels, from a file
    chosen with probability proportional to its number of waveforms.
    Chunked HDF5 storage is recommended for faster reads.

    Args:
        fnames:
            Paths to HDF5 files from which to sample data.
        channels:
            Datasets to read and stack along the channel axis.
        batch_size:
            Number of waveforms to load per batch.
        batches_per_epoch:
            Total number of batches to generate across all workers.
        chunk_size:
            Maximum number of consecutive waveforms to read at a time.
            Each file must contain at least the smaller of this value
            and ``batch_size`` waveforms.
        path:
            Optional slash-delimited path to the group containing the
            datasets. If omitted, the datasets are read from the root.
    """

    def __init__(
        self,
        fnames: Iterable[Path | str],
        channels: Iterable[str],
        batch_size: int,
        batches_per_epoch: int,
        chunk_size: int = 1000,
        path: Path | str | None = None,
    ) -> None:
        self.fnames = tuple(fnames)
        self.channels = tuple(channels)
        self.batch_size = batch_size
        self.batches_per_epoch = batches_per_epoch
        self.chunk_size = chunk_size
        self.path = None if path is None else str(path)

    def _group(self, f: h5py.File) -> h5py.Group:
        return f if self.path is None else f[self.path]

    @cached_property
    def _metadata(self) -> tuple[dict[Path | str, int], int]:
        sizes = {}
        waveform_size = 0
        required_size = min(self.chunk_size, self.batch_size)
        for fname in self.fnames:
            with h5py.File(fname, "r") as f:
                dset = self._group(f)[self.channels[0]]
                rows, waveform_size = dset.shape
                if rows < required_size:
                    raise ValueError(
                        f"File {fname} contains {rows} waveform rows, "
                        f"but at least {required_size} are required"
                    )
                sizes[fname] = rows
                if dset.chunks is None:
                    warnings.warn(
                        f"File {fname} contains datasets that were generated "
                        "without using chunked storage. This can have "
                        "severe performance impacts at data loading time.",
                        category=ContiguousHdf5Warning,
                        stacklevel=2,
                    )
        return sizes, waveform_size

    @property
    def sizes(self) -> dict[Path | str, int]:
        return self._metadata[0]

    @property
    def waveform_size(self) -> int:
        return self._metadata[1]

    @property
    def num_channels(self) -> int:
        return len(self.channels)

    @property
    def chunks_per_batch(self) -> int:
        return math.ceil(self.batch_size / self.chunk_size)

    @property
    def total(self) -> int:
        return sum(self.sizes.values())

    @cached_property
    def probs(self) -> np.ndarray:
        return np.array([size / self.total for size in self.sizes.values()])

    def __len__(self) -> int:
        return self.batches_per_epoch

    def sample_batch(self) -> WaveformTensor:
        batch = np.zeros(
            (self.batch_size, self.num_channels, self.waveform_size)
        )
        with ExitStack() as stack:
            groups = {}
            for i in range(self.chunks_per_batch):
                fname = np.random.choice(self.fnames, p=self.probs)
                batch_start = i * self.chunk_size
                chunk_size = min(
                    self.chunk_size, self.batch_size - batch_start
                )
                max_start = self.sizes[fname] - chunk_size
                start = np.random.randint(0, max_start + 1)
                if fname not in groups:
                    f = stack.enter_context(h5py.File(fname, "r"))
                    groups[fname] = self._group(f)
                group = groups[fname]
                for j, channel in enumerate(self.channels):
                    batch[batch_start : batch_start + chunk_size, j] = group[
                        channel
                    ][start : start + chunk_size]
        return torch.tensor(batch)

    def __iter__(self) -> Iterator[WaveformTensor]:
        for _ in range(_batches_for_worker(self.batches_per_epoch)):
            yield self.sample_batch()
