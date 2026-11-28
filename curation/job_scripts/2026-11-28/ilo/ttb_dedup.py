"""Find duplicate content in Thru the Bible Ilokano downloads (dwnd, read-only) by title.

The TTB feed carries ~22-minute lessons (Ilocano book names, e.g. "Genesis 3:14-4:5", "Dagiti Salmo 23") and whole-book
compilations (English book names, 2-22 h, e.g. "Genesis"), and most compilations appear twice (two encodings, different
SHA256, posted a day apart). A compilation is assumed to contain the lessons of its book. This script lists, per ledger
item (= recording_id in prepared/VAD rows): the kept compilation per book, twin compilations, and lessons whose book has
a compilation. Exact-PCM checks do not catch these; acoustic confirmation is still open.

python3 ttb_dedup.py --output ttb_dedup.json LEDGER_DIR [LEDGER_DIR ...]   (dirs under ~/chika-curation/curation/outputs)
"""
import argparse, json, re, sqlite3
from pathlib import Path

OUT = Path.home() / 'chika-curation/curation/outputs'
BOOKS = {'Leviticus': 'Levitico', 'Numbers': 'Numero', 'Deuteronomy': 'Deuteronomio', 'Psalms': 'Dagiti Salmo',
         'Ephesians': 'Taga-Efeso', 'Ezekiel': 'Ezekiel', 'Hebrews': 'Hebreo', 'Amos': 'Amos', 'Jonah': 'Jonas',
         'Zechariah': 'Zacarias', 'Matthew': 'Mateo', '2 Samuel': '2 Samuel', 'Ezra': 'Ezra', 'Nehemiah': 'Nehemias',
         'Proverbs': 'Dagiti Proverbio', 'Ecclesiastes': 'Eclesiastes', 'Hosea': 'Oseas', 'Nahum': 'Nahum',
         'Habakkuk': 'Habakuk', 'Genesis': 'Genesis', 'Judges': 'Uk-ukom', 'Acts': 'Dagiti Aramid', 'Romans': 'Taga-Roma',
         '1 Corinthians': '1 Taga-Corinto', '2 Corinthians': '2 Taga-Corinto', 'Esther': 'Ester',
         'Philippians': 'Taga-Filipos', 'The Song of Solomon': 'Kanta ni Solomon', 'Isaiah': 'Isaias',
         '1 Thessalonians': '1 Taga-Tesalonica', 'Joel': 'Joel', 'Micah': 'Mikias', 'Revelation': 'Paltiing',
         'Exodus': 'Exodo', 'Joshua': 'Josue', 'Ruth': 'Ruthi', '1 Samuel': '1 Samuel', '1 Kings': '1 Ar-ari',
         '2 Kings': '2 Ar-ari', '1 Chronicles': '1 Cronicas', '2 Chronicles': '2 Cronicas', 'Job': 'Job',
         'Jeremiah': 'Jeremias', 'Lamentations': 'Lamentations', 'Daniel': 'Daniel', 'Obadiah': 'Obadias',
         'Zephaniah': 'Sofonias', 'Haggai': 'Haggeo', 'Malachi': 'Malakias', 'Mark': 'Marcos', 'Luke': 'Lukas',
         'John': 'Juan', 'Galatians': 'Taga-Galatia', 'Colossians': 'Taga-Colosas', '2 Thessalonians': '2 Taga-Tesalonica',
         '1 Timothy': '1 Timoteo', '2 Timothy': '2 Timoteo', 'Titus': 'Tito', 'Philemon': 'Filemon', 'James': 'Santiago',
         '1 Peter': '1 Pedro', '2 Peter': '2 Pedro', '1 John': '1 Juan', '2 John': '2 Juan', '3 John': '3 Juan',
         'Jude': 'Judas'}
COMPILATION_S = 7200


def lesson_book(title):
    return re.sub(r'(\s+Pacauna.*|\s*[\d:\-\u2011, ]+\s*)$', '', title or '').strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('ledgers', nargs='+')
    a = p.parse_args()
    items = []
    for led in a.ledgers:
        db = sqlite3.connect(f'file:{OUT / led / "state.sqlite"}?mode=ro', uri=True)
        for iid, t, d, st in db.execute("SELECT id,title,duration,status FROM items WHERE source_id='ttb-ilokano'"):
            if st in ('downloaded', 'remote', 'previously_prepared') and d:
                items.append(dict(id=iid, ledger=led, title=t, seconds=d))
    keep, twins = {}, []
    for it in sorted((i for i in items if i['seconds'] >= COMPILATION_S), key=lambda i: (a.ledgers.index(i['ledger']), i['id'])):
        if it['title'] in keep:
            twins.append(dict(it, twin_of=keep[it['title']]['id']))
        else:
            keep[it['title']] = it
    covered = {BOOKS.get(t, t) for t in keep}
    inside = [dict(i, book=lesson_book(i['title'])) for i in items
              if i['seconds'] < COMPILATION_S and lesson_book(i['title']) in covered]
    h = lambda xs: round(sum(x['seconds'] for x in xs) / 3600, 3)
    summary = dict(ledgers=a.ledgers, file_hours=h(items), compilations_kept_hours=h(keep.values()),
                   twin_compilation_hours=h(twins), lessons_inside_compilation_hours=h(inside),
                   est_unique_hours=round(h(items) - h(twins) - h(inside), 3),
                   unmapped_compilations=sorted(t for t in keep if t not in BOOKS),
                   duplicate_recording_ids=sorted({x['id'] for x in twins} | {x['id'] for x in inside}),
                   twins=twins, lessons_inside=inside, kept=list(keep.values()))
    a.output.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k not in ('twins', 'lessons_inside', 'kept', 'duplicate_recording_ids')}))
    print('duplicate recordings:', len(summary['duplicate_recording_ids']))


if __name__ == '__main__':
    main()
