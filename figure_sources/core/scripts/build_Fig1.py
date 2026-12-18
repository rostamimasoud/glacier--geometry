"""Monochrome, data-to-evaluation workflow from stored study counts."""
from redraw_common import *
from matplotlib.patches import Rectangle, FancyArrowPatch
S=J('summary_v2.json')
fig=plt.figure(figsize=(7.3,5.25))
a=fig.add_axes([.03,.76,.94,.19]);a.set(xlim=(0,1),ylim=(0,1));a.axis('off')
title(a,'a','From source records to a monitoring screen')
blocks=[('Audit records','500 catalogue records\nDates and glacier IDs'),('Define risk sets','40 training events\n28 evaluation events'),('Fit nested models','Population + region\nAdd geometry, then state'),('Evaluate rankings','Within-region allocation\nRobustness and coverage')]
for i,(head,body) in enumerate(blocks):
 x=i*.255
 a.add_patch(Rectangle((x,.1),.235,.72,fc='white',ec='.35',lw=.75))
 a.text(x+.1175,.64,head,ha='center',va='center',fontsize=8.5,fontweight='bold')
 a.text(x+.1175,.35,body,ha='center',va='center',fontsize=8,linespacing=1.5)
 if i<3:a.add_patch(FancyArrowPatch((x+.235,.46),(x+.254,.46),arrowstyle='-|>',mutation_scale=9,lw=.8,color='.25'))
b=fig.add_axes([.03,.335,.94,.325]);b.set(xlim=(0,1),ylim=(0,1));b.axis('off')
title(b,'b','Event windows')
centres=[.33,.505,.68,.89]
rows=[(.81,'Event window',['2000-2004','2005-2009','2010-2015','2016-2025']),(.62,'First-reported events',[str(S['W1_pos']),str(S['W2_pos']),str(S['W3_pos']),str(S['TE_pos'])]),(.41,'Elevation-change data',['Unavailable','2000-2004','2005-2009*','2010-2014*']),(.20,'20-year warming data',['1980-1999','1985-2004','1990-2009','1996-2015'])]
for y,label,vals in rows:
 b.text(0,y,label,va='center',fontsize=8)
 for x,v in zip(centres,vals):b.text(x,y,v,ha='center',va='center',fontsize=8,fontweight='bold' if y==.62 else 'normal')
for y in [.71,.51,.30,.085]:b.plot([0,1],[y,y],color='.8',lw=.5)
b.plot([.25,.76],[.94,.94],color='black',lw=.8);b.text(.505,1.01,'Training',ha='center',fontsize=8.3,fontweight='bold')
b.plot([.80,.98],[.94,.94],color='black',lw=.8);b.text(.89,1.01,'Held-out evaluation',ha='center',fontsize=8.3,fontweight='bold')
b.text(0,-.04,'* Also compared with the preceding five-year rate. Static input epochs can postdate early events.',fontsize=7.7)
c=fig.add_axes([.03,.055,.94,.20]);c.set(xlim=(0,1),ylim=(0,1));c.axis('off')
title(c,'c','Nested models and the separate 2026 check')
for y,model,desc in [( .8,'B0','Population within 50 km + regional effects'),(.58,'B1','B0 + log area'),(.36,'B2','B1 + relief, mean slope and maximum elevation'),(.10,'FULL','B2 + bed topography, thickness, temperature, warming and elevation change')]:
 c.text(0,y,model,fontweight='bold',fontsize=8.3,va='center');c.text(.09,y,desc,fontsize=8,va='center')
fig.text(.03,.012,'2026: frozen historical models; 2 source-supported cases + 1 provisional case. No formal two-case test.',fontsize=7.7)
save(fig,'Fig1')
print('Fig1 written')
