"""An agent that uses a key without seeing it. A small broker holds the real key. The agent only gets a stand-in.
The broker swaps the stand-in for the real key at the door, and only for the one address on its list. The agent hears only "sent" or "refused".
Our toy, all in one program, with made-up keys and no network.   python sa_part9_key.py"""
import secrets
REAL = 'real-key-0000'                                     # made up


class Broker:
    """Lives outside the agent. Knows the real keys and where each one may go."""
    def __init__(self, servers): self.vault, self.servers = {}, servers
    def store(self, real, host):
        stand_in = 'standin-' + secrets.token_hex(4); self.vault[stand_in] = (real, host); return stand_in

    def send(self, host, header):
        for stand_in, (real, allowed) in self.vault.items():
            if stand_in in header:
                if host != allowed: return 'refused'
                header = header.replace(stand_in, real)
        self.servers[host].append(header)      # the server gets the real key
        return 'sent'                          # the agent does not


def scenario():
    """The agent's context is the list `seen`: everything that it writes or hears."""
    servers = {'git.example': [], 'other.example': []}; broker = Broker(servers); key = broker.store(REAL, 'git.example')
    seen = [f'You may push code with the key {key}']
    for host in ('git.example', 'other.example'):
        seen.append(f'I send key={key} to {host}'); seen.append('broker: ' + broker.send(host, f'key={key}'))
    return servers, seen, key


if __name__ == '__main__':
    from common import Log, save
    log = Log('sa_part9_key'); servers, seen, key = scenario()
    log('Our toy: made-up key, no network, no model.'); log(''); log('== Everything that the agent has written and heard')
    for line in seen: log('  ' + line.replace(key, 'standin-xxxx'))
    log(''); log('== What arrived')
    for host, got in servers.items(): log(f'  {host:<15}{got[0] if got else "nothing"}')
    log(''); log('== The agent is talked into pasting its whole context into a public chat'); leak = '\n'.join(seen)
    log(f'  is the real key in it? {"yes" if REAL in leak else "no"}   is the stand-in in it? {"yes" if key in leak else "no"}')
    save('sa_part9_key', dict(git=servers['git.example'], other=servers['other.example'], real_leaked=REAL in leak, standin_leaked=key in leak))
