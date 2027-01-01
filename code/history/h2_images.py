"""Free pictures from Wikimedia Commons for the pages of part2.md: checks the licence, makes them smaller, saves to public/img/writings/history/."""
import io, json, os, re, sys, time, urllib.parse, urllib.request
from PIL import Image
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'public', 'img', 'writings', 'history')
UA = {'User-Agent': 'history-article/1.0'}
FILES = [('h2-hubel', 'File:34. Tagung 1984 Mediziner; Eröffnung am 25.6.- David Hubel - LABW - Staatsarchiv Freiburg W 134 Nr. 122979b.jpeg', 500),
         ('h2-bengio', 'File:Yoshua Bengio 2019 cropped.jpg', 500), ('h2-anfinsen', 'File:Christian B. Anfinsen, NIH portrait, 1969.jpg', 500),
         ('h2-hassabis-jumper', 'File:Demis Hassabis and John Jumper at 2024 Nobel Prize Conference 2.jpg', 960)]


def get(url):
    for i in range(12):
        try: return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
        except Exception as e: print('  retry', e); time.sleep(40 + 10 * i)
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
