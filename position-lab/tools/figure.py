"""Regenerate the README chart from the observed reader and ranking summaries."""
import json
from pathlib import Path

base = Path(__file__).resolve().parents[1]
reader = json.loads((base/'results/reader.json').read_text())
rank = json.loads((base/'results/ranking.json').read_text())
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="940" height="320" viewBox="0 0 940 320" role="img" aria-label="Reader hits and document placement">',
       '<rect width="940" height="320" rx="18" fill="#10273d"/>']


def text(x,y,value,size=16,color='#f4fbff',weight=400):
    svg.append(f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" fill="{color}" font-weight="{weight}">{value}</text>')


def panel(x, title, note, data, scale):
    text(x,48,title,23,weight=700)
    text(x,79,note,15,'#b6ccdc')
    for i,(label,val) in enumerate(data):
        y = 116+52*i
        text(x,y+12,label,16)
        svg.append(f'<rect x="{x+107}" y="{y}" width="205" height="13" rx="4" fill="#2e485e"/>')
        svg.append(f'<rect x="{x+107}" y="{y}" width="{val/scale*205:.2f}" height="13" rx="4" fill="#58dbc3"/>')
        text(x+328,y+13,f'{val*100:.2f}%',17,weight=700)
    text(x,285,f'Scale   0–{scale*100:.0f}%     /     '+('answer hits' if x<100 else 'gold at first or last slot'),14,'#b6ccdc')


panel(32,'Does the reader find the answer?',f'BERT-Tiny   /   {reader["counts"]["retained"]:,} questions   /   3 passages',
      [(k.title(),reader['metrics'][k]['estimate']) for k in ['first','middle','last']],.20)
m = rank['by_size']['20']['metrics']
panel(490,'Where does the passage land?', 'BM25   /   2,655 questions   /   20 passages',
      [(k.title(),m['bm25_'+k+'_edge']['estimate']) for k in ['sorted','alternating']],.25)
svg.append('</svg>')
(base/'docs/summary.svg').write_text('\n'.join(svg)+'\n')
