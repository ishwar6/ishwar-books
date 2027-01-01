"""Pictures from Wikimedia Commons for the pages made from part 7. The licence and the author come from the file page; see results/h7_images.json."""
import html, io, json, os, re, sys, time, urllib.parse, urllib.request
from PIL import Image
H = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(H, '..', '..', 'public', 'img', 'writings', 'history')
LOG = os.path.join(H, 'results', 'h7_images.json')
UA = {'User-Agent': 'history-article/1.0'}
FILES = [
    ('img-h7-shannon', 'File:C.E. Shannon. Tekniska museet 43069.jpg', 700),
    ('img-h7-markov', 'File:AAMarkov.jpg', 500),
    ('img-h7-kaplan', 'File:Jared Kaplan 2025.jpg', 700),
    ('img-h7-petabox', 'File:IA PetaBox front.jpg', 600),
    ('img-h7-jaccard', 'File:Étude comparative de la distribution florale dans une portion des Alpes et du Jura.pdf', 700),
    ('img-h7-lamport', 'File:Leslie Lamport.jpg', 600),
    ('img-h7-dalles', 'File:Google Data Center, The Dalles.jpg', 900),
    ('img-h7-hinton', 'File:Geoffrey Hinton at the 2024 Nobel Lectures.jpg', 800),
    ('img-h7-dean', 'File:Jeff Dean in 2025 01.jpg', 700),
]


def get(url):
    for i in range(6):
        try: return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40).read()
        except Exception as e: err = e; time.sleep(5 + 5 * i)
    print('   failed', err)


if __name__ == '__main__':
    log = json.load(open(LOG)) if os.path.exists(LOG) else {}
    for name, title, w in FILES:
        if sys.argv[1:] and name not in sys.argv[1:] or not sys.argv[1:] and name in log: continue
        raw = get('https://commons.wikimedia.org/w/api.php?' + urllib.parse.urlencode(dict(action='query', titles=title, prop='imageinfo', iiprop='url|extmetadata', iiurlwidth=w, format='json')))
        p = next(iter(json.loads(raw)['query']['pages'].values())) if raw else {}
        if 'imageinfo' not in p: print(name, 'not found'); continue
        i = p['imageinfo'][0]; m = i['extmetadata']
        g = lambda k: html.unescape(re.sub('<[^>]+>', '', str(m.get(k, {}).get('value', '')))).strip()
        b = get(i.get('thumburl') or i['url'])
        if not b: continue
        im = Image.open(io.BytesIO(b)).convert('RGB')
        if im.width > w: im = im.resize((w, int(im.height * w / im.width)), Image.LANCZOS)
        im.save(os.path.join(OUT, name + '.jpg'), quality=84)
        log[name] = dict(licence=g('LicenseShortName'), artist=g('Artist')[:160], date=g('DateTimeOriginal')[:60], what=g('ImageDescription')[:300], page=i['descriptionurl'], size=im.size)
        print(name, json.dumps(log[name], ensure_ascii=False)); json.dump(log, open(LOG, 'w'), indent=1, ensure_ascii=False); time.sleep(3)
