"""Portable graphics primitives extracted from the original poster builder."""
from pathlib import Path
import os,base64,csv,hashlib,html,json,math,statistics,textwrap
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT
OUT=Path(os.environ.get('CIS6200_POSTER_OUTPUT',str(ROOT/'poster')))
OUT.mkdir(parents=True,exist_ok=True)
FONT_OPTIONS=[
 (Path('/System/Library/Fonts/Supplemental'),['Arial.ttf','Arial Bold.ttf','Arial Italic.ttf']),
 (Path('/usr/share/fonts/truetype/dejavu'),['DejaVuSans.ttf','DejaVuSans-Bold.ttf','DejaVuSans-Oblique.ttf']),
 (Path('/usr/share/fonts/truetype/liberation2'),['LiberationSans-Regular.ttf','LiberationSans-Bold.ttf','LiberationSans-Italic.ttf']),
 (Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts',['arial.ttf','arialbd.ttf','ariali.ttf'])]
if os.environ.get('CIS6200_POSTER_FONT_DIR'):
 FONT_OPTIONS.insert(0,(Path(os.environ['CIS6200_POSTER_FONT_DIR']),['Arial.ttf','Arial Bold.ttf','Arial Italic.ttf']))
for directory,names in FONT_OPTIONS:
 if all((directory/name).is_file() for name in names):
  for style,name in zip(('regular','bold','italic'),names):pdfmetrics.registerFont(TTFont(style,str(directory/name)))
  break
else:raise FileNotFoundError('Install Arial, DejaVu Sans or Liberation Sans, or set CIS6200_POSTER_FONT_DIR.')
NAVY='#142C40';INK='#183448';MUTED='#546774';LINE='#CDD8DD';PALE='#F1F5F4'
TEAL='#087E80';TEAL_LIGHT='#E4F2EE';PURPLE='#6551A5';ORANGE='#C06A39';ORANGE_LIGHT='#F9EEE5';BLUE='#327BBA'
HEAD_COLORS=[BLUE,TEAL,ORANGE,PURPLE]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class Scene:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.ops = []
        self.text_bounds = []

    def rect(self, x, y, w, h, fill=None, stroke=None, sw=1, radius=0):
        self.ops.append(('rect', x, y, w, h, fill, stroke, sw, radius))

    def line(self, x1, y1, x2, y2, color=LINE, sw=1, dash=None):
        self.ops.append(('line', x1, y1, x2, y2, color, sw, dash))

    def poly(self, pts, fill=None, stroke=None, sw=1):
        self.ops.append(('poly', pts, fill, stroke, sw))

    def circle(self, x, y, r, fill=None, stroke=None, sw=1):
        self.ops.append(('circle', x, y, r, fill, stroke, sw))

    def text(self, x, y, text, size=24, color=INK, style='regular', align='left'):
        # y is the top of a typographic em box, not a baseline.
        width = pdfmetrics.stringWidth(text, style, size)
        xx = x - (width / 2 if align == 'center' else width if align == 'right' else 0)
        self.text_bounds.append((xx, y, width, size, text))
        self.ops.append(('text', xx, y, text, size, color, style))

    def wrap(self, x, y, text, width, size=24, leading=None, color=INK, style='regular'):
        leading = leading or size * 1.28
        words, lines, current = text.split(), [], ''
        for word in words:
            candidate = (current + ' ' + word).strip()
            if current and pdfmetrics.stringWidth(candidate, style, size) > width:
                lines.append(current)
                current = word
            else:
                current = candidate
        if current:
            lines.append(current)
        for i, line in enumerate(lines):
            self.text(x, y + i * leading, line, size, color, style)
        return y + len(lines) * leading

    def math(self, x, y, runs, size=33, color=INK):
        """Editable text runs with true superscripts/subscripts, in row-vector convention."""
        baseline=y+.82*size
        for run in runs:
            if isinstance(run,str):
                txt,scale,dy,style=run,1,0,'italic'
            else:
                txt,scale,dy,style=run
            fs=size*scale
            self.text(x,baseline+dy-.82*fs,txt,fs,color,style)
            x+=pdfmetrics.stringWidth(txt,style,fs)
        return x

    def arrow(self, pts, color=INK, sw=3, head=10):
        for a, b in zip(pts, pts[1:]):
            self.line(*a, *b, color, sw)
        a, b = pts[-2:]
        angle = math.atan2(b[1] - a[1], b[0] - a[0])
        p = [(b[0], b[1]),
             (b[0] - head * math.cos(angle) + head * .48 * math.sin(angle),
              b[1] - head * math.sin(angle) - head * .48 * math.cos(angle)),
             (b[0] - head * math.cos(angle) - head * .48 * math.sin(angle),
              b[1] - head * math.sin(angle) + head * .48 * math.cos(angle))]
        self.poly(p, color)

    def embed(self, other, x, y, scale=1):
        self.ops.append(('embed', other, x, y, scale))
        for bx, by, bw, bh, txt in other.text_bounds:
            self.text_bounds.append((x + scale*bx, y + scale*by, scale*bw, scale*bh, txt))

    def _pdf(self, c):
        def col(v):
            return tuple(int(v[i:i+2], 16)/255 for i in (1, 3, 5))
        for op in self.ops:
            kind, *a = op
            if kind == 'embed':
                sub, x, y, scale = a
                c.saveState(); c.translate(x, self.h-y-scale*sub.h); c.scale(scale, scale)
                sub._pdf(c); c.restoreState(); continue
            c.saveState()
            if kind == 'text':
                x, y, text, size, color, style = a
                c.setFillColorRGB(*col(color)); c.setFont(style, size)
                c.drawString(x, self.h-y-.82*size, text)
            elif kind == 'line':
                x1,y1,x2,y2,color,sw,dash = a
                c.setStrokeColorRGB(*col(color)); c.setLineWidth(sw)
                if dash: c.setDash([float(v) for v in dash.split()])
                c.line(x1,self.h-y1,x2,self.h-y2)
            elif kind == 'rect':
                x,y,w,h,fill,stroke,sw,radius = a
                if fill: c.setFillColorRGB(*col(fill))
                if stroke: c.setStrokeColorRGB(*col(stroke))
                c.setLineWidth(sw)
                if radius: c.roundRect(x,self.h-y-h,w,h,radius,stroke=bool(stroke),fill=bool(fill))
                else: c.rect(x,self.h-y-h,w,h,stroke=bool(stroke),fill=bool(fill))
            elif kind == 'circle':
                x,y,r,fill,stroke,sw = a
                if fill: c.setFillColorRGB(*col(fill))
                if stroke: c.setStrokeColorRGB(*col(stroke))
                c.setLineWidth(sw); c.circle(x,self.h-y,r,stroke=bool(stroke),fill=bool(fill))
            elif kind == 'poly':
                pts,fill,stroke,sw = a
                if fill: c.setFillColorRGB(*col(fill))
                if stroke: c.setStrokeColorRGB(*col(stroke))
                c.setLineWidth(sw)
                p=c.beginPath();p.moveTo(pts[0][0],self.h-pts[0][1])
                for x,y in pts[1:]: p.lineTo(x,self.h-y)
                p.close();c.drawPath(p,stroke=bool(stroke),fill=bool(fill))
            c.restoreState()

    def pdf(self, path, title):
        c=canvas.Canvas(str(path), pagesize=(self.w,self.h),pageCompression=1)
        c.setTitle(title);c.setAuthor('Rafael Hajjar');c.setSubject('CIS 6200 research poster draft; evidence through 29 November 2026')
        self._pdf(c);c.showPage();c.save()

    def _svg_body(self):
        parts=[]
        for op in self.ops:
            kind,*a=op
            if kind == 'embed':
                sub,x,y,scale=a
                parts.append(f'<g transform="translate({x} {y}) scale({scale})">{sub._svg_body()}</g>')
            elif kind == 'text':
                x,y,txt,size,color,style=a
                weight='700' if style=='bold' else '400'
                italic='italic' if style=='italic' else 'normal'
                parts.append(f'<text x="{x}" y="{y+.82*size}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}" font-style="{italic}" fill="{color}">{html.escape(txt)}</text>')
            elif kind == 'line':
                x1,y1,x2,y2,color,sw,dash=a
                dd=f' stroke-dasharray="{dash}"' if dash else ''
                parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}"{dd}/>')
            elif kind == 'rect':
                x,y,w,h,fill,stroke,sw,radius=a
                parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill or "none"}" stroke="{stroke or "none"}" stroke-width="{sw}"/>')
            elif kind == 'circle':
                x,y,r,fill,stroke,sw=a
                parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill or "none"}" stroke="{stroke or "none"}" stroke-width="{sw}"/>')
            elif kind == 'poly':
                pts,fill,stroke,sw=a
                pp=' '.join(f'{x},{y}' for x,y in pts)
                parts.append(f'<polygon points="{pp}" fill="{fill or "none"}" stroke="{stroke or "none"}" stroke-width="{sw}"/>')
        return ''.join(parts)

    def svg(self,path,title):
        Path(path).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}pt" height="{self.h}pt" viewBox="0 0 {self.w} {self.h}"><title>{html.escape(title)}</title><rect width="100%" height="100%" fill="white"/>{self._svg_body()}</svg>')
