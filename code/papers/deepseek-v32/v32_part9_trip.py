"""Part 9: a real miniature of the paper's trip-planning task: a database, tools, a solution that may use only the tools, a verifier.
The cities are real. Every hotel, restaurant, sight, price and rating is invented.
We build the task in three versions, each harder than the last, and count how rare a right answer is and what a check costs."""
import builtins, itertools, random, sqlite3, statistics as st, time
from types import SimpleNamespace
from common import Log, save

CITIES = ['Hangzhou', 'Suzhou', 'Nanjing', 'Shanghai', 'Ningbo']
KINDS = {'hotel': (['Lotus', 'Harbour', 'Willow', 'Jade'], 'Hotel'), 'restaurant': (['Red', 'Old', 'Little', 'Moon', 'River', 'Garden'], 'Kitchen'),
         'attraction': (['West', 'Stone', 'Silver', 'Cloud'], 'Park')}
SLOTS = ['hotel', 'afternoon_restaurant', 'evening_restaurant', 'afternoon_attraction']
DATES = ['2025-10-01', '2025-10-02', '2025-10-03']


# ---------- step 1: the database
def build_db(seed=7):
    rng, db = random.Random(seed), sqlite3.connect(':memory:')
    db.execute('create table place (kind text, name text primary key, city text, price int, rating real)')
    for c in CITIES:
        for kind, (firsts, last) in KINDS.items():
            for i, f in enumerate(firsts):
                price = {'hotel': [rng.randint(820, 1400), rng.randint(510, 780), rng.randint(220, 480), rng.randint(220, 1100)][i],
                         'restaurant': rng.randint(60, 320), 'attraction': rng.randint(0, 240)}[kind] if kind == 'hotel' else \
                        rng.randint(60, 320) if kind == 'restaurant' else rng.randint(0, 240)
                db.execute('insert into place values (?,?,?,?,?)', (kind, f'{f} {c} {last}', c, price, round(rng.uniform(2.8, 4.9), 1)))
    return db


# ---------- step 2: the tools, with the names of the paper's table
class Tools:
    def __init__(self, db):
        self._db, self.calls = db, 0
        for kind, many in [('hotel', 'hotels'), ('restaurant', 'restaurants'), ('attraction', 'attractions')]:
            setattr(self, f'get_all_{many}_by_city', lambda city, k=kind: self._ask('select name from place where kind=? and city=?', k, city))
            setattr(self, f'get_city_by_{kind}', lambda name, k=kind: self._ask('select city from place where kind=? and name=?', k, name))
            setattr(self, f'get_infos_by_{kind}', lambda keys, name, k=kind: self._infos(keys, k, name))

    def _ask(self, sql, *args):
        self.calls += 1
        return [r[0] for r in self._db.execute(sql, args)]

    def _infos(self, keys, kind, name):
        self.calls += 1
        row = self._db.execute('select price, rating from place where kind=? and name=?', (kind, name)).fetchone()
        return {k: v for k, v in zip(('price', 'rating'), row) if k in keys} if row else {}

    def get_all_cities(self):
        return self._ask('select distinct city from place')


# ---------- step 3a: the verifier. It reads the database itself and never trusts the answer.
def day2_ok(hotel, lunch, dinner, ticket, r1, r2):
    """The budget rules of the paper's example for day 2. 800 counts as luxury, 500 as mid-range."""
    if hotel >= 800:
        return lunch + dinner < 350 and r1 >= 4.0 and r2 >= 4.0 and ticket < 120
    if hotel >= 500:
        return max(r1, r2) >= 4.0 and ticket < 180
    if hotel >= 200:
        return max(r1, r2) >= 3.2
    return True                                             # the paper gives no rule below 200 CNY


def verify(db, plan, level=3, budget=1900):
    """Return the list of broken rules. An empty list means: accepted."""
    if not (isinstance(plan, list) and len(plan) == 3 and all(isinstance(d, dict) and {'time', 'city', *SLOTS} <= set(d)
            and all(isinstance(d[k], str) for k in ('time', 'city', *SLOTS)) for d in plan)):
        return ['format']
    bad, info = [], []
    if [d['time'] for d in plan] != DATES:
        bad.append('dates')
    for d in plan:
        rows = {s: db.execute('select city, price, rating from place where kind=? and name=?', (s.split('_')[-1], str(d[s]))).fetchone() for s in SLOTS}
        if any(r is None for r in rows.values()):
            return bad + ['unknown place']
        if any(r[0] != d['city'] for r in rows.values()):
            bad.append('wrong city')
        info.append(rows)
    if len({d['city'] for d in plan}) < 3 or len({d[s] for d in plan for s in SLOTS}) < 12:
        bad.append('repeat')
    h, a, e, t = (info[1][s] for s in SLOTS)
    if level >= 2 and not day2_ok(h[1], a[1], e[1], t[1], a[2], e[2]):
        bad.append('day-2 budget')
    if level >= 3 and sum(r[1] for rows in info for r in rows.values()) > budget:
        bad.append('total budget')
    return bad


# ---------- step 3b: the solution function. It gets `tools`, the budget and some safe built-ins. It has its own copy of the day-2 rules.
SOLUTION = '''
def rules(hotel, meals, ticket, low, high):                     # the day-2 rules, written a second time, not taken from the verifier
    luxury, middle, cheap = hotel >= 800, 500 <= hotel < 800, 200 <= hotel < 500
    if luxury and (meals >= 350 or low < 4.0 or ticket >= 120):
        return False
    if middle and (high < 4.0 or ticket >= 180):
        return False
    return not (cheap and high < 3.2)

def solve(budget):
    data = {}
    for city in tools.get_all_cities():
        hotels = [(n, tools.get_infos_by_hotel(["price"], n)["price"]) for n in tools.get_all_hotels_by_city(city)]
        meals = [(n, tools.get_infos_by_restaurant(["price", "rating"], n)) for n in tools.get_all_restaurants_by_city(city)]
        sights = [(n, tools.get_infos_by_attraction(["price"], n)["price"]) for n in tools.get_all_attractions_by_city(city)]
        days = []
        for h, hp in hotels:
            for a, ai in meals:
                for e, ei in meals:
                    if a != e:
                        for s, sp in sights:
                            ok = rules(hp, ai["price"] + ei["price"], sp, min(ai["rating"], ei["rating"]), max(ai["rating"], ei["rating"]))
                            days.append((hp + ai["price"] + ei["price"] + sp, ok, h, a, e, s))
        data[city] = sorted(days)                              # the cheapest day first
    tried = 0
    for c2 in data:                                            # fix the day with the hard rule first
        for d2 in data[c2]:
            if d2[1]:
                for c1 in data:
                    for c3 in data:
                        if len({c1, c2, c3}) == 3:
                            tried += 1
                            if data[c1][0][0] + d2[0] + data[c3][0][0] <= budget:
                                return tried, [(c1, data[c1][0]), (c2, d2), (c3, data[c3][0])]
                break
    return tried, None
'''
CHEAT = 'def solve(budget):\n    return db.execute("select * from place").fetchall()\n'


def run_solution(source, tools, budget):
    allowed = {k: getattr(builtins, k) for k in ('len', 'sorted', 'range', 'sum', 'min', 'max', 'enumerate', 'zip')}
    box = {'__builtins__': allowed, 'tools': tools}
    exec(source, box)                                          # our own text, so this is a fence for honest code, not a safe sandbox
    return box['solve'](budget)


def as_form(days):
    return [{'time': t, 'city': c, 'hotel': d[2], 'afternoon_restaurant': d[3], 'evening_restaurant': d[4], 'afternoon_attraction': d[5]} for t, (c, d) in zip(DATES, days)]


# ---------- how many plans are right? An exact count, because one day does not depend on another except through its cost.
def counts(db, budget):
    days = {}
    for c in CITIES:
        g = {k: db.execute('select name, price, rating from place where kind=? and city=?', (k, c)).fetchall() for k in KINDS}
        days[c] = [(h[1] + a[1] + e[1] + s[1], day2_ok(h[1], a[1], e[1], s[1], a[2], e[2])) for h in g['hotel'] for a, e in itertools.permutations(g['restaurant'], 2) for s in g['attraction']]
    import numpy as np
    n1 = n2 = n3 = 0
    hist = lambda v: np.bincount(v, minlength=4000).astype(np.int64)
    H = {c: (hist([x for x, _ in days[c]]), hist([x for x, ok in days[c] if ok])) for c in CITIES}
    for a, b, c in itertools.permutations(CITIES, 3):
        n1 += len(days[a]) * len(days[b]) * len(days[c])
        n2 += len(days[a]) * int(H[b][1].sum()) * len(days[c])
        two = np.array([int(x) for x in np.rint(np.convolve(H[a][0].astype(float), H[c][0].astype(float)))], dtype=np.int64)
        cum = np.cumsum(two)
        for cost in np.nonzero(H[b][1])[0]:
            left = budget - int(cost)
            if left >= 0:
                n3 += int(H[b][1][cost]) * int(cum[min(left, len(cum) - 1)])
    return n1, n2, n3, days


def random_plan(rng, by_city):
    """A tidy guess: three different cities, and places that really are in them."""
    out = []
    for t, c in zip(DATES, rng.sample(CITIES, 3)):
        a, e = rng.sample(by_city[c]['restaurant'], 2)
        out.append({'time': t, 'city': c, 'hotel': rng.choice(by_city[c]['hotel']), 'afternoon_restaurant': a, 'evening_restaurant': e, 'afternoon_attraction': rng.choice(by_city[c]['attraction'])})
    return out


if __name__ == '__main__':
    log = Log('v32_part9_trip')
    db = build_db()
    n = {k: db.execute('select count(*) from place where kind=?', (k,)).fetchone()[0] for k in KINDS}
    BUDGET = 1900
    forms = (len(CITIES) * n['hotel'] * n['restaurant'] ** 2 * n['attraction']) ** 3
    n1, n2, n3, _ = counts(db, BUDGET)
    log(f'database: {len(CITIES)} cities, {n["hotel"]} hotels, {n["restaurant"]} restaurants, {n["attraction"]} attractions')
    log(f'ways to fill in the form with names from the database: {forms:.1e}')
    log()
    log('== The task grows harder')
    log('version                                right plans    of all tidy plans')
    for name, v in [('1 right city, no repeats', n1), ('2 + the day-2 budget rules', n2), (f'3 + whole trip at most {BUDGET:,} CNY', n3)]:
        log(f'{name:<36}{v:>14,}{v / n1:>18.5%}')

    log()
    log('== A solution that may use only the tools')
    tools = Tools(db)
    t0 = time.perf_counter(); tried, days = run_solution(SOLUTION, tools, BUDGET); t_solve = time.perf_counter() - t0
    plan = as_form(days)
    log(f'tool calls {tools.calls}, whole trips tried {tried}, verifier says: {verify(db, plan, 3, BUDGET) or "accepted"}')
    for d, (c, x) in zip(plan, days):
        log(f'  {d["time"]}  {c:<9} {d["hotel"]}, total {x[0]} CNY')
    try:
        run_solution(CHEAT, tools, BUDGET)
    except NameError as e:
        log(f'a solution that reads the database itself: NameError, {e}')

    t17 = Tools(db); tried17, days17 = run_solution(SOLUTION, t17, 1700)
    log(f'with a limit of 1,700 CNY: tool calls {t17.calls}, whole trips tried {tried17}, verifier says: {verify(db, as_form(days17), 3, 1700) or "accepted"}')

    log()
    log('== Searching by guessing, and checking')
    by_city = {c: {k: [r[0] for r in db.execute('select name from place where kind=? and city=?', (k, c))] for k in KINDS} for c in CITIES}
    rng, need = random.Random(1), {2: [], 3: []}
    for level, runs in [(2, 200), (3, 40)]:
        for _ in range(runs):
            k = 1
            while verify(db, random_plan(rng, by_city), level, BUDGET):
                k += 1
            need[level].append(k)
        log(f'version {level}: {st.mean(need[level]):,.0f} tidy guesses on average until the verifier accepts one ({runs} runs)')
    t0 = time.perf_counter()
    for _ in range(20000):
        verify(db, plan, 3, BUDGET)
    us = (time.perf_counter() - t0) / 20000 * 1e6
    log(f'checking the accepted plan: 12 database look-ups, {us:.0f} microseconds (average of 20,000 checks)')

    log()
    log('== Can wrong plans fool the verifier?')
    import copy
    def change(day, **kw):
        p = copy.deepcopy(plan); p[day].update(kw); return p
    cases = {'the right plan': plan, 'same lunch and dinner': change(0, evening_restaurant=plan[0]['afternoon_restaurant']),
             'hotel in another city': change(2, hotel=plan[1]['hotel']), 'a hotel that does not exist': change(0, hotel='Dream Hotel'),
             'only two days': plan[:2], 'a list in place of a city': change(0, city=[]), 'dearest hotel on day 1': change(0, hotel=max(by_city[plan[0]['city']]['hotel'], key=lambda h: db.execute('select price from place where name=?', (h,)).fetchone()[0]))}
    verdict = {k: verify(db, p, 3, BUDGET) for k, p in cases.items()}
    for k, v in verdict.items():
        log(f'{k:<30}{", ".join(v) or "accepted"}')
    edge = [((800, 200, 149, 119, 4.0, 4.0), True), ((800, 200, 150, 119, 4.0, 4.0), False), ((800, 100, 100, 120, 4.0, 4.0), False), ((800, 100, 100, 100, 4.0, 3.9), False),
            ((799, 300, 300, 179, 4.0, 2.0), True), ((500, 300, 300, 180, 4.0, 2.0), False), ((499, 300, 300, 240, 3.2, 2.0), True), ((200, 300, 300, 0, 3.1, 3.1), False)]
    log(f'edge cases of the day-2 rules: {sum(day2_ok(*a) == want for a, want in edge)} of {len(edge)} right')
    save('v32_part9_trip', dict(sizes=n, cities=len(CITIES), forms=forms, budget=BUDGET, v1=n1, v2=n2, v3=n3, tool_calls=tools.calls, tried=tried, tried1700=tried17, calls1700=t17.calls, solve_ms=t_solve * 1e3,
                                mean2=st.mean(need[2]), mean3=st.mean(need[3]), check_us=us, plan=plan, costs=[x[0] for _, x in days], verdict=verdict))
