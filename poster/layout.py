"""Unchanged drawing functions used by poster draft 04."""
from types import SimpleNamespace
import graphics as b
S=b.Scene
OUT=b.OUT
BLUE='#093571';MID='#24568A';INK='#131D27';GRAY='#52616C';RULE='#B8C7D4';TEAL='#087E80';PURPLE='#7253A9';ORANGE='#C4773E'
COLORS=['#2D7EA6','#078F80','#CE7938','#B85170']
v2=SimpleNamespace(ROUTES=[0,2,1,1,3,0],MEMBERS=[[1,6],[3,4],[2],[5]])


def sub(t):return (t,.6,7,'italic')

def sup(t):return (t,.6,-9,'regular')

def n(t):return (t,1,0,'regular')

def bar(s,x,y,w,title,size=27):
    s.rect(x,y,w,43,BLUE)
    s.text(x+w/2,y+9,title,size,'#FFFFFF','bold','center')

def head(s,x,y,w,title):
    s.text(x,y,title,26,INK,'bold')
    s.line(x,y+34,x+w,y+34,MID,1.4)

def para(s,x,y,w,t,size=23,leading=28,color=INK,style='regular'):
    return s.wrap(x,y,t,w,size,leading,color,style)

def handoff():
    s=S(800,258)
    # The small source reads the prefix once; only question/tail processing is native to B.
    s.text(95,0,'Document prefix',23,BLUE,'bold','center')
    s.text(695,0,'Question / answer tail',22,PURPLE,'bold','center')
    s.arrow([(95,29),(95,63)],BLUE,2.5,8)
    s.arrow([(695,29),(695,63)],PURPLE,2.5,8)
    for x,w,letter,sz,col in [(5,180,'A','0.6B',TEAL),(605,185,'B','1.7B',PURPLE)]:
        s.rect(x,75,w,126,col,stroke=col,sw=1)
        s.text(x+w/2,91,f'FROZEN {letter}',22,'#FFFFFF','bold','center')
        s.text(x+w/2,131,sz,38,'#FFFFFF','bold','center')
    s.arrow([(198,137),(275,137)],TEAL,2.8,9)
    for yy,txt in [(83,'A keys'),(147,'A values')]:
        s.rect(288,yy,195,53,'#E8F2F1',TEAL,1.5)
        s.text(385,yy+14,txt,26,TEAL,'bold','center')
    s.arrow([(594,101),(496,101)],PURPLE,2.7,9)
    s.text(544,67,'q_B',22,PURPLE,'italic','center')
    s.arrow([(496,179),(594,179)],TEAL,2.7,9)
    s.text(544,199,'readout',20,TEAL,'bold','center')
    s.text(385,222,'Retain A’s cache + routes',24,TEAL,'bold','center')
    return s

def connectivity(kind):
    s=S(206,85)
    if kind=='lazy':
        rr=[0,2,1,3,0,2]
        for i in range(4):
            for t in range(6):
                s.rect(17+t*25,9+i*16,20,12,COLORS[i] if rr[t]==i else '#E5E9EC')
        s.arrow([(174,40),(204,40)],TEAL,2,7)
    else:
        for i in range(8):
            yy=7+i*10
            chosen=kind=='dense' or i==3
            s.circle(20,yy,4.4,TEAL if chosen else '#CFD8DF')
            if chosen:s.arrow([(30,yy),(183,42)],PURPLE if kind=='dense' else TEAL,1.25,5)
        s.circle(195,42,8,PURPLE)
    return s

def routes():
    s=S(804,340)
    s.text(0,0,'One target KV head h = 0; four candidate source heads',21,GRAY)
    gx,pitch,cw=109,98,86
    for t in range(6):s.text(gx+t*pitch+cw/2,43,f't{t+1}',22,GRAY,'bold','center')
    for h,col in enumerate(COLORS):
        yy=77+h*47
        s.text(0,yy+10,f'Head {h}',22,col,'bold')
        for t in range(6):
            xx=gx+t*pitch;sel=v2.ROUTES[t]==h
            s.rect(xx,yy,cw,39,col if sel else '#E9EDF0')
            s.line(xx+43,yy+5,xx+43,yy+34,'#FFFFFF' if sel else '#D2DADD',1)
            s.text(xx+22,yy+9,'K',21,'#FFFFFF' if sel else '#9AA7AF','bold' if sel else 'regular','center')
            s.text(xx+64,yy+9,'V',21,'#FFFFFF' if sel else '#9AA7AF','bold' if sel else 'regular','center')
    s.math(0,284,['r',sub('h'),n('(t)')],25,BLUE)
    for t,h in enumerate(v2.ROUTES):
        xx=gx+t*pitch
        s.rect(xx,277,cw,41,COLORS[h])
        s.text(xx+cw/2,284,str(h),27,'#FFFFFF','bold','center')
    return s

def group_strip():
    s=S(804,108)
    for h,col in enumerate(COLORS):
        xx=h*203
        s.rect(xx,0,188,38,col)
        s.text(xx+94,7,f'Group {h}',24,'#FFFFFF','bold','center')
        s.rect(xx,38,188,61,'#FFFFFF',col,1.2)
        s.text(xx+94,53,', '.join('t'+str(t) for t in v2.MEMBERS[h]),27,col,'bold','center')
    return s

def lazy_read():
    s=S(804,245)
    # A single expert's key and value paths, with one normalizer shared by all groups.
    s.circle(38,43,27,PURPLE)
    s.math(22,28,['q',sub('B')],28,'#FFFFFF')
    s.arrow([(75,43),(103,43)],PURPLE,2.4,8)
    s.rect(115,12,157,63,'#F0EDF8',PURPLE,1.3)
    s.math(145,28,['W',sub('K,s'),sup('T')],30,PURPLE)
    s.arrow([(285,43),(328,43)],PURPLE,2.4,8)
    s.math(342,27,['q',sub('s')],31,PURPLE)
    s.arrow([(396,43),(432,43)],PURPLE,2.4,8)
    s.circle(463,43,20,BLUE)
    s.circle(463,43,3.7,'#FFFFFF')
    s.rect(552,12,240,63,'#E8F1F1',TEAL,1.3)
    s.text(672,30,'Selected source keys',22,TEAL,'bold','center')
    s.arrow([(540,43),(495,43)],TEAL,2.4,8)
    s.arrow([(463,72),(463,121),(549,121)],BLUE,2.3,8)
    s.text(485,86,'scores',20,GRAY)
    para(s,0,98,400,'Repeat for each routed group. Affine biases and score scaling are omitted here.',19,23,GRAY)
    s.rect(562,91,230,61,BLUE)
    s.text(677,101,'Joint softmax',23,'#FFFFFF','bold','center')
    s.text(677,129,'all groups + native tail',19,'#FFFFFF',align='center')
    s.arrow([(677,157),(677,169),(400,169),(400,181)],BLUE,2.2,7)
    s.text(496,143,'α',23,BLUE,'italic')
    s.rect(0,185,218,56,'#E8F1F1',TEAL,1.3)
    s.text(109,201,'Source values',22,TEAL,'bold','center')
    s.arrow([(230,213),(287,213)],TEAL,2.4,8)
    s.rect(300,185,185,56,'#E8F1F1',TEAL,1.3)
    s.math(322,200,[n('Σ '),'α',sub('t'),n(' V'),sub('s,t')],27,TEAL)
    s.arrow([(497,213),(531,213)],TEAL,2.4,8)
    s.rect(542,185,120,56,'#E8F1F1',TEAL,1.3)
    s.math(565,200,['W',sub('V,s')],27,TEAL)
    s.arrow([(674,213),(724,213)],TEAL,2.4,8)
    s.math(740,199,['o',sub('s')],29,TEAL)
    return s
