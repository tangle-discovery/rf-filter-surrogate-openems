"""Unpack data/*.tar.xz into runs/ and check every file against data/index.jsonl.

python3 unpack.py    (about 240 MB on disk)
"""
import hashlib,json,re,tarfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def digest(b):return hashlib.sha256(b).hexdigest()

def read_index():
    return [json.loads(line) for line in (ROOT/'data/index.jsonl').read_text().splitlines()]

def main():
    rows={r['id']:r for r in read_index()};seen=set()
    for archive in sorted((ROOT/'data').glob('*.tar.xz')):
        with tarfile.open(archive,'r:xz') as tf:
            for item in tf:
                assert item.isfile() and re.fullmatch('[a-z0-9_]+/(spec|layout|sparams).json',item.name),item.name
                run,name=item.name.split('/');b=tf.extractfile(item).read()
                assert digest(b)==rows[run][name[:-5]],item.name
                assert (run,name) not in seen;seen.add((run,name))
                d=ROOT/'runs'/run;d.mkdir(parents=True,exist_ok=True);(d/name).write_bytes(b)
    assert len(seen)==3*len(rows)
    print('unpacked and checked',len(rows),'simulations')

if __name__=='__main__':main()
