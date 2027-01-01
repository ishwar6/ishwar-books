"""Free pictures from Wikimedia Commons for the pages of part1.md: checks the licence, makes them smaller, saves to public/img/writings/history/."""
import io, json, os, re, sys, time, urllib.parse, urllib.request
from PIL import Image
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'public', 'img', 'writings', 'history')
UA = {'User-Agent': 'history-article/1.0'}
FILES = [('h1-pitts', 'File:Lettvin Pitts.jpg', 490), ('h1-symbolics', 'File:Symbolics3640.JPG', 480),
         ('h1-hopfield-photo', 'File:John Hopfield at the 2024 Nobel Lectures (cropped).jpg', 600),
         ('h1-nobel', 'File:John J. Hopfield and Geoffrey E. Hinton, 2024 Nobel Prize Laureate in Physics.jpg', 900),
         ('h1-hochreiter', 'File:Sepp Hochreiter.JPG', 600)]


def get(url):
    for i in range(5):
        try: return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
        except Exception as e: print('  retry', e); time.sleep(10 + 10 * i)
    return None


for name, title, w in FILES:
    path = os.path.join(OUT, name + '.jpg')
    if os.path.exists(path) and '--again' not in sys.argv: continue
    q = urllib.parse.urlencode(dict(action='query', titles=title, prop='imageinfo', iiprop='url|extmetadata', iiurlwidth=w, format='json'))
    p = next(iter(json.loads(get('https://commons.wikimedia.org/w/api.php?' + q))['query']['pages'].values()))
    if 'imageinfo' not in p: print(title, 'MISSING'); continue
    i = p['imageinfo'][0]; m = i['extmetadata']; g = lambda k: re.sub('<[^>]+>', '', m.get(k, {}).get('value', '') or '').strip()[:160]
    im = Image.open(io.BytesIO(get(i.get('thumburl') or i['url']))).convert('RGB')
    if im.width > w: im = im.resize((w, int(im.height * w / im.width)), Image.LANCZOS)
    im.save(path, quality=84); print(name, im.size, '|', g('LicenseShortName'), '|', g('Artist'), '|', g('DateTimeOriginal'), '|', g('ImageDescription'), '|', i['descriptionurl']); time.sleep(4)
