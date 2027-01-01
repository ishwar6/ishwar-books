"""Photos of source 3 from Wikimedia Commons: download, check the licence, resize, save to public/img/writings/history/. Prints licence and author."""
import io, json, re, sys, time, urllib.parse, urllib.request
from PIL import Image
from h3_common import ROOT
Image.MAX_IMAGE_PIXELS = None
OUT = ROOT / 'public/img/writings/history'
UA = {'User-Agent': 'history-article/1.0'}
FILES = [
    ('img-p100', 'File:Nvidia@16nm@Pascal@GP100@Tesla P100@T Taiwan 1912A1 PN9G70.S6W GP100-897-A1 DSC06336-DSC06336.jpg', 1000),
    ('img-denoise', 'File:Example of Denoising Diffusion models.png', 1100),
    ('img-kahneman', 'File:Daniel Kahneman (3283955327).jpg', 900),
    ('img-hassabis-jumper', 'File:Demis Hassabis and John Jumper at 2024 Nobel Prize Conference 3.jpg', 1000),
]


def get(url):
    for i in range(7):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90).read()
        except Exception as e:
            print('  retry', e); time.sleep(12 + 8 * i)
    raise SystemExit('failed ' + url)


if __name__ == '__main__':
    for name, title, w in FILES:
        if sys.argv[1:] and name not in sys.argv[1:]: continue
        q = urllib.parse.urlencode(dict(action='query', titles=title, prop='imageinfo', iiprop='url|extmetadata', iiurlwidth=w, format='json'))
        i = next(iter(json.loads(get('https://commons.wikimedia.org/w/api.php?' + q))['query']['pages'].values()))['imageinfo'][0]
        g = lambda k: re.sub('<[^>]+>', '', i['extmetadata'].get(k, {}).get('value', '') or '').strip()
        im = Image.open(io.BytesIO(get(i.get('thumburl') or i['url']))).convert('RGB')
        if im.width > w: im = im.resize((w, im.height * w // im.width), Image.LANCZOS)
        p = OUT / (name + '.jpg'); im.save(p, quality=84)
        print(f"{name}: {im.size} {p.stat().st_size // 1024} KB | {g('LicenseShortName')} | {g('Artist')[:80]} | {g('ImageDescription')[:300]} | {i['descriptionurl']}"); time.sleep(6)
