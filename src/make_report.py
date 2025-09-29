import argparse
import glob
import os
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import matplotlib.image as mpimg


def make_pdf(images_dir: str, out_pdf: str):
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    images = (
        sorted(glob.glob(os.path.join(images_dir, "qq_h*.png")))
        + sorted(glob.glob(os.path.join(images_dir, "pit_h*.png")))
    )
    if not images:
        # create empty with a page noting no images
        with PdfPages(out_pdf) as pdf:
            fig = plt.figure(figsize=(8.5, 11))
            plt.text(0.5, 0.5, "No images found to include.", ha='center', va='center', fontsize=16)
            plt.axis('off')
            pdf.savefig(fig)
            plt.close(fig)
        return
    with PdfPages(out_pdf) as pdf:
        for img_path in images:
            img = mpimg.imread(img_path)
            fig = plt.figure(figsize=(8.5, 11))
            plt.imshow(img)
            plt.title(os.path.basename(img_path))
            plt.axis('off')
            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images_dir', type=str, default='reports')
    ap.add_argument('--out_pdf', type=str, default='reports/residual_diagnostics.pdf')
    args = ap.parse_args()
    make_pdf(args.images_dir, args.out_pdf)
    print(args.out_pdf)


if __name__ == '__main__':
    main()


