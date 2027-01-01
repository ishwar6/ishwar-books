"""Two historical documents, cut from scans on galton.org: Plate IX of Galton (1886) and the table of 'Vox populi' (Nature, 1907)."""
import os, pymupdf
from PIL import Image
from h4_common import DL, HERE
OUT = os.path.join(HERE, '../../public/img/writings/history')
for pdf, page, box, name, w in (('galton_reg.pdf', 3, (0.035, 0.065, 0.665, 0.955), 'img-h4-plate', 1100), ('vox.pdf', 0, (0.535, 0.070, 0.935, 0.433), 'img-h4-vox', 900)):
    im = pymupdf.open(os.path.join(DL, pdf))[page].get_pixmap(dpi=300).pil_image().convert('L')
    im = im.crop([int(f * s) for f, s in zip(box, (*im.size, *im.size))]); im = im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)
    im.save(os.path.join(OUT, name + '.png'), optimize=True); print(name, im.size)
