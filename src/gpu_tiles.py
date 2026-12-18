"""Gather and scatter entire FFT tile batches with one CUDA launch each."""
SOURCE = r"""
extern "C" __global__
void gather(const float* source, const int* tiles, float* work,
            int count, int block, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int area = block * block;
    if (i >= count * area) return;
    const int* tile = tiles + 4 * (i / area);
    int row = (i % area) / block;
    int col = i % block;
    work[i] = source[(tile[0] + row) * width + tile[1] + col];
}
extern "C" __global__
void gather_reflect(const float* source, const int* tiles, float* work,
                    int count, int block, int width, int halo) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int area = block * block;
    if (i >= count * area) return;
    const int* tile = tiles + 4 * (i / area);
    int row = tile[0] + (i % area) / block - halo;
    int col = tile[1] + i % block - halo;
    int period = 2 * (width - 1);
    row = abs(row) % period;
    col = abs(col) % period;
    if (row >= width) row = period - row;
    if (col >= width) col = period - col;
    work[i] = source[row * width + col];
}
extern "C" __global__
void scatter(const float* work, const int* tiles, float* output,
             int count, int block, int halo, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int core = block - 2 * halo;
    int area = core * core;
    if (i >= count * area) return;
    int index = i / area;
    const int* tile = tiles + 4 * index;
    int row = (i % area) / core;
    int col = i % core;
    if (row < tile[2] && col < tile[3]) {
        output[(tile[0] + row) * width + tile[1] + col] =
            work[(index * block + halo + row) * block + halo + col];
    }
}
"""


class BatchedTiles:
    def __init__(self, cp, transform, tiles, gains, block, halo, batch, n, direct_boundary=False):
        import numpy as np

        self.int32 = np.int32
        self.cp, self.transform = cp, transform
        self.direct_boundary = direct_boundary
        self.tiles = cp.asarray(tiles, dtype=cp.int32)
        self.gains = gains
        self.block, self.halo, self.batch = block, halo, batch
        self.core = block - 2 * halo
        self.extension = (-n) % self.core
        self.output = cp.empty((n, n), dtype=cp.float32)
        self.workspace = cp.empty((min(batch, len(tiles)), block, block), dtype=cp.float32)
        module = cp.RawModule(code=SOURCE)
        self.gather = module.get_function("gather_reflect" if direct_boundary else "gather")
        self.scatter = module.get_function("scatter")

    def __call__(self, image):
        source = image
        if not self.direct_boundary:
            source = self.cp.pad(image, ((self.halo, self.halo + self.extension),) * 2, mode="reflect")
        for k in range(0, len(self.tiles), self.batch):
            subset = self.tiles[k:k + self.batch]
            count = len(subset)
            work = self.workspace[:count]
            block_width = self.int32(self.block)
            arguments = (source, subset, work, self.int32(count), block_width, self.int32(source.shape[1]))
            if self.direct_boundary:
                arguments += (self.int32(self.halo),)
            self.gather(((count * self.block**2 + 255) // 256,), (256,), arguments)
            spectrum = self.transform.rfft2(work)
            spectrum *= self.gains[k:k + count]
            filtered = self.transform.irfft2(spectrum, s=(self.block, self.block))
            self.scatter(((count * self.core**2 + 255) // 256,), (256,),
                         (filtered, subset, self.output, self.int32(count), block_width,
                          self.int32(self.halo), self.int32(image.shape[1])))
        return self.output

