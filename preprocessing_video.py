from VideoDataset import PreprocessVideo

dataset = PreprocessVideo(
    'datasets/ks_toyota_gt86__mugello__20261204_0009.mp4',
    1000,
    "datasets/batches/toyota_gt86/mugello",
    'datasets/ks_toyota_gt86__mugello__20261204_0009.csv'
)

dataset.create_batches()

