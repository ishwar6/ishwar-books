"""Historical pictures of source parts 4 and 5 from Wikimedia Commons, with author and licence. One slow request at a time.
Usage: python h4_images.py [name ...]   (no name: all). Missing files are reported, never guessed."""
import io, json, os, re, sys, time, urllib.error, urllib.parse, urllib.request
from PIL import Image
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../public/img/writings/history')
UA = {'User-Agent': 'history-article/1.0'}
FILES = [
    ('img-h4-gauss', 'File:Carl Friedrich Gauß, Pastellgemälde von Johann Christian August Schwartz, 1803, ohne Rahmen.jpg', 560),
    ('img-h4-ceres', 'File:Ceres - RC3 - Haulani Crater (22381131691) (cropped).jpg', 640),
    ('img-h4-mcfadden', 'File:Daniel McFadden 01 (cropped).JPG', 500),
    ('img-h4-versicolor', 'File:Iris versicolor 3.jpg', 800),
    ('img-h4-fisher', 'File:Youngronaldfisher2.JPG', 480),
    ('img-h5-theseus', 'File:Theseus Maze by Claude Shannon, 1952 - MIT Museum - DSC03702.JPG', 900),
]


def get(url):
    for i in range(8):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code == 404: raise
            wait = int(e.headers.get('Retry-After') or 0) or 30 * (i + 1)
            print(f'  {e.code}, wait {wait} s', flush=True); time.sleep(wait)
    raise SystemExit('gave up: ' + url)


if __name__ == '__main__':
    for name, title, w in FILES:
        if sys.argv[1:] and name not in sys.argv[1:]: continue
        q = urllib.parse.urlencode(dict(action='query', titles=title, prop='imageinfo', iiprop='url|extmetadata', iiurlwidth=w, format='json'))
        p = next(iter(json.loads(get('https://commons.wikimedia.org/w/api.php?' + q))['query']['pages'].values()))
        if 'imageinfo' not in p: print(name, 'MISSING', title, flush=True); time.sleep(5); continue
        i = p['imageinfo'][0]; g = lambda k: re.sub('<[^>]+>', '', i['extmetadata'].get(k, {}).get('value', '') or '').strip().replace('\n', ' ')
        time.sleep(3); im = Image.open(io.BytesIO(get(i.get('thumburl') or i['url']))).convert('RGB')
        if im.width > w: im = im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)
        im.save(os.path.join(OUT, name + '.jpg'), quality=84)
        print(f"{name}.jpg {im.size} | {g('LicenseShortName')} | {g('Artist')[:90]} | {g('DateTimeOriginal')[:40]} | {i['descriptionurl']}", flush=True); time.sleep(5)
