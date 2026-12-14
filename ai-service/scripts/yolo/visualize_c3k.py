from pathlib import Path
import torch
import matplotlib.pyplot as plt
from c3k import C3k


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    model = C3k(32, 64, n=2).eval()
    x = torch.randn(1, 32, 56, 56)
    maps = model.stages(x)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), layout='constrained')
    fig.suptitle('C3k | Trung bình trị tuyệt đối theo kênh • Dữ liệu và trọng số ngẫu nhiên')
    for ax, (name, t) in zip(axes.flat, maps.items()):
        print(name, tuple(t.shape))
        im = ax.imshow(t[0].abs().mean(0).numpy(), cmap='viridis')
        ax.set_title(f'{name}\n{tuple(t.shape)}')
        ax.axis('off')
        fig.colorbar(im, ax=ax, shrink=.65)
    axes[1, 3].axis('off')
    axes[1, 3].text(0, .6, 'A và B cùng nhận Input.\nConcat ghép 32 + 32 kênh.\nMỗi ô có thang màu riêng.')
    path = Path('runs/yolo_lab/c3k/branches.png')
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(path.resolve())


if __name__ == '__main__':
    main()
