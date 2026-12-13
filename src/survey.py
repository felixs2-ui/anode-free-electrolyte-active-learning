"""Run from project3. Inspect CSV records without executing notebooks or pickles."""
from pathlib import Path
import csv, hashlib, io, json, zipfile, collections

repo = Path('reference/AL-anode-free')
archive = Path('data/raw/AL-anode-free.zip')
record = json.loads(Path('report/record.json').read_bytes())['files']
assert len(record)==1 and archive.stat().st_size==record[0]['size']
assert 'md5:'+hashlib.md5(archive.read_bytes()).hexdigest()==record[0]['checksum']
known = {}
with open('report/files.csv','w',encoding='utf-8-sig',newline='') as f, open('report/tables.csv','w',encoding='utf-8-sig',newline='') as g:
    files, tables = csv.writer(f), csv.writer(g)
    files.writerow(['path','bytes','sha256','identical_repo_file'])
    tables.writerow(['path','bytes','data_rows','columns','width_mismatches','ordered_header_json'])
    def scan(path, data, local=False):
        digest=hashlib.sha256(data).hexdigest()
        files.writerow([path,len(data),digest,known.get(digest,'')])
        if local: known[digest]=path
        if path.lower().endswith('.csv') and '/__MACOSX/' not in path:
            rows=csv.reader(io.TextIOWrapper(io.BytesIO(data),encoding='utf-8-sig',newline=''))
            header=next(rows)
            widths=collections.Counter(len(row) for row in rows if row)
            n=sum(widths.values())
            tables.writerow([path,len(data),n,len(header),n-widths[len(header)],json.dumps(header,ensure_ascii=False)])
    for p in sorted(repo.rglob('*')):
        if p.is_file() and '.git' not in p.parts: scan(p.as_posix(),p.read_bytes(),True)
    scan(archive.as_posix(),archive.read_bytes())
    with zipfile.ZipFile(archive) as z:
        print(collections.Counter(Path(i.filename).suffix for i in z.infolist() if not i.is_dir()))
        for i in z.infolist():
            if not i.is_dir(): scan(archive.as_posix()+'!/'+i.filename,z.read(i))

