"""Figure 4: real Sentinel-2 RGB scenes with static IceBoost glacier-mask outlines.

Satellite pixels are provided as georeferenced RGB GeoTIFF crops, with actual
acquisition dates and UTM bounds in metadata.json. No imagery is synthesized.
The four map extents exactly retain the earlier study figure's metric extents.
All regional rankings and case decisions remain unchanged.
"""
from redraw_common import *
import tifffile
from pyproj import Transformer
from matplotlib.patches import Polygon, Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from matplotlib import patheffects as pe
from PIL import Image

SAT=DATA/'satellite'
SATMETA=json.loads((SAT/'metadata.json').read_text())
PRIOR=J('prior_spatial_provenance.json')['local_maps']

PR=J('prospective_2026.json')
U=pd.read_csv(DATA/'units_v2.csv.gz')
U=U[U.had_event_2016_2025.eq(0)].copy()
assert len(U)==PR['n_risk_units']
C=pd.read_csv(DATA/'events_2026_candidates.csv').set_index('event_id')
MP=pd.read_csv(DATA/'events_2026_mapped.csv').set_index('event_id')
CD=pd.read_csv(DATA/'events_2026_raw_candidates_detail.csv')
E=pd.DataFrame(PR['events']).set_index('event_id')
ICE=DATA/'iceboost_grids'
IDS=['A1_LangtangLirung','A3_Suldenferner','A11_MuztaghAta2','A9_Humantay']
NAMES=['Langtang Lirung','Suldenferner','Muztagh Ata','Humantay']
RANK_COLOURS=['#C8CDD0','#8FAAB9','#527D94','#183D54']
used={}

def grid(gid):
    path=ICE/f'{gid}.tif'
    if not path.exists():raise FileNotFoundError(f'Missing bundled source grid: {path}')
    with tifffile.TiffFile(path) as tf:
        p=tf.pages[0];a=p.asarray().astype(float)
        dx,dy=p.tags['ModelPixelScaleTag'].value[:2]
        x0,y0=p.tags['ModelTiepointTag'].value[3:5]
        gk=p.tags['GeoKeyDirectoryTag'].value
        epsg=int({gk[i]:gk[i+3] for i in range(4,len(gk),4)}[3072])
        md=p.tags['GDAL_METADATA'].value
    assert a.ndim==3 and a.shape[2]==5
    used[gid]={'file':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
               'epsg':epsg,'pixel_size_m':[dx,dy],'gdal_metadata':md}
    return dict(gid=gid,mask=np.isfinite(a[...,0]),surface=a[...,3],
                x=x0+(np.arange(a.shape[1])+.5)*dx,y=y0-(np.arange(a.shape[0])+.5)*dy,
                dx=dx,dy=dy,epsg=epsg)

def segments(g):
    x=np.r_[g['x'][0]-g['dx'],g['x'],g['x'][-1]+g['dx']]
    y=np.r_[g['y'][0]+g['dy'],g['y'],g['y'][-1]-g['dy']]
    f,ax=plt.subplots();co=ax.contour(x,y,np.pad(g['mask'].astype(float),1),levels=[.5]);ss=co.allsegs[0];plt.close(f)
    return ss

fig=plt.figure(figsize=(7.2,7.45))
a=fig.add_axes([.06,.745,.92,.225]);title(a,'a','2026 cases and frozen geometry rankings')
geo=J('ne_110m_land.geojson')
for feature in geo['features']:
    g=feature['geometry'];polys=[g['coordinates']] if g['type']=='Polygon' else g['coordinates']
    for poly in polys:a.add_patch(Polygon(poly[0],fc='#F3F3F3',ec='#B5B5B5',lw=.25,zorder=1))
bins=np.digitize(U.pct_B2.values*100,[75,90,99])
for k in range(4):
    q=bins==k;a.scatter(U.cenlon[q],U.cenlat[q],s=[.3,.5,.8,1.4][k],color=RANK_COLOURS[k],lw=0,alpha=.8,rasterized=True,zorder=2+k)
# Leader lines link the four study locations to readable labels; the summit
# points are locator coordinates and never interpreted as failure origins.
for e,label,xytext in zip(IDS,['b  A1','c  A3','d  A11','e  A9'],[(117,8),(25,67),(60,61),(-102,5)]):
    row=C.loc[e];a.plot(row.lon,row.lat,marker='o',ms=4.3,mfc='white',mec=INK,mew=.8,zorder=9)
    a.annotate(label,(row.lon,row.lat),xytext=xytext,fontsize=7.5,fontweight='bold',
               arrowprops={'arrowstyle':'-','lw':.7,'color':INK},zorder=10)
a.set(xlim=(-180,180),ylim=(-58,85),xticks=[-120,-60,0,60,120],yticks=[-30,0,30,60])
a.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{abs(int(v))}°'+('W' if v<0 else 'E' if v>0 else '')))
a.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{abs(int(v))}°'+('S' if v<0 else 'N' if v>0 else '')))
a.tick_params(length=2,pad=2,labelsize=6.7)
legend=[Line2D([],[],ls='',marker='o',ms=4,mfc=c,mec='none',label=l) for c,l in zip(RANK_COLOURS,['<75','75-<90','90-<99','≥99'])]
a.legend(handles=legend,title='Within-region B2 percentile',loc='lower left',bbox_to_anchor=(0,-.275),ncol=4,frameon=False,
         fontsize=7,title_fontsize=7,handletextpad=.25,columnspacing=1.0,borderaxespad=0)
fig.text(.57,.708,f'{len(U):,} glaciers in the catalogue-based risk set',fontsize=7,ha='left')

positions=[[.06,.475,.435,.19],[.545,.475,.435,.19],[.06,.235,.435,.19],[.545,.235,.435,.19]]
local_info={}
for ix,(event,name,pos) in enumerate(zip(IDS,NAMES,positions)):
    ax=fig.add_axes(pos);row=C.loc[event];mp=MP.loc[event]
    provisional=event.startswith('A11');ambiguous=event.startswith('A9')
    if ambiguous:
        mainids=[g for g,v in PR['ambiguous'][0]['candidates'].items() if isinstance(v,dict)]
    else:mainids=[mp.rgi_id]
    nearby=CD[CD.event_id.eq(event)].copy()
    nearby=nearby[nearby.d_mask_km.le(3.0)|nearby.rgi_id.isin(mainids)]
    grids={r:grid(r) for r in nearby.rgi_id}
    epsg=grids[mainids[0]]['epsg'];trans=Transformer.from_crs(4326,epsg,always_xy=True)
    px,py=trans.transform(row.lon,row.lat)
    outlines={gid:segments(g) for gid,g in grids.items()}
    def conv(gid,points):
        g=grids[gid]
        xx,yy=points[:,0],points[:,1]
        if g['epsg']!=epsg:xx,yy=Transformer.from_crs(g['epsg'],epsg,always_xy=True).transform(xx,yy)
        return np.column_stack([(xx-px)/1000,(yy-py)/1000])
    outlines={gid:[conv(gid,s) for s in segs] for gid,segs in outlines.items()}
    focus=np.concatenate([s for gid in mainids for s in outlines[gid]]+[np.array([[0,0]])])
    xmin,ymin=focus.min(axis=0);xmax,ymax=focus.max(axis=0)
    cx,cy=(xmin+xmax)/2,(ymin+ymax)/2
    width=max(xmax-xmin+1.0,(ymax-ymin+.65)*2.15)
    height=width/2.15
    extent=[cx-width/2,cx+width/2,cy-height/2,cy+height/2]
    assert np.allclose(extent,PRIOR[event]['map_extent_km'],rtol=0,atol=1e-8)
    assert PRIOR[event]['projection']==f'EPSG:{epsg}'
    satinfo=SATMETA[event]
    bgpath=SAT/f'{event}.tif'
    with Image.open(bgpath) as im:
        rgb=np.asarray(im.convert('RGB'))
    bounds=satinfo['bounds_relative_km']
    assert len(bounds)==4 and bounds[0]<bounds[1] and bounds[2]<bounds[3]
    # Crops may include a fraction of a native pixel beyond the plotting extent.
    assert bounds[0]<=extent[0]+.02 and bounds[1]>=extent[1]-.02
    assert bounds[2]<=extent[2]+.02 and bounds[3]>=extent[3]-.02
    ax.imshow(rgb,extent=bounds,origin='upper',interpolation='nearest',zorder=0)
    ax.set(xlim=extent[:2],ylim=extent[2:])
    for gid,g in grids.items():
        selected=gid in mainids
        for s in outlines[gid]:
            ax.add_patch(Polygon(s,closed=True,fill=False,
                                 ec='#F7DE68' if selected else '#F4F4F4',lw=.80 if selected else .38,
                                 alpha=.95 if selected else .5,
                                 ls=(0,(3,2)) if provisional and selected else '-',
                                 path_effects=[pe.withStroke(linewidth=1.65 if selected else .85,
                                                           foreground='#151515',alpha=.8 if selected else .55)],
                                 zorder=3 if selected else 1))
    # A1 marker uses the independently documented HiRISK source point; the map centre retains the archived matching point. A3/A9/A11 points are summit lookup locations.
    if ix==0:
        hx,hy=trans.transform(85.528159,28.288708)
        ax.plot((hx-px)/1000,(hy-py)/1000,marker='*',ms=7.4,mfc='white',mec=INK,mew=.65,zorder=9)
    else:ax.plot(0,0,marker='+',ms=7,mec='white',mew=1.1,zorder=9,
                 path_effects=[pe.withStroke(linewidth=2.1,foreground=INK)])
    ax.text(.978,.065,f"Sentinel-2 | {satinfo['date']}",transform=ax.transAxes,
            ha='right',va='bottom',fontsize=6.5,color='white',zorder=15,
            bbox={'facecolor':'black','edgecolor':'none','alpha':.52,'pad':2})
    # North is grid north in the stated local UTM projection.
    ax.annotate('N',xy=(.94,.91),xytext=(.94,.73),xycoords='axes fraction',ha='center',va='center',fontsize=7,
                color='white',path_effects=[pe.withStroke(linewidth=1.7,foreground=INK)],
                arrowprops={'arrowstyle':'-|>','lw':.8,'color':'white',
                            'path_effects':[pe.withStroke(linewidth=1.8,foreground=INK)]},zorder=12)
    scale=1 if width<7 else 2
    sx=cx-width*.45;sy=cy-height*.42
    ax.plot([sx,sx+scale],[sy,sy],c='white',lw=1.5,zorder=12,
            path_effects=[pe.withStroke(linewidth=2.8,foreground=INK)])
    ax.text(sx+scale/2,sy+height*.045,f'{scale} km',ha='center',fontsize=6.4,zorder=12,color='white',
            path_effects=[pe.withStroke(linewidth=1.8,foreground=INK)])
    ax.set_aspect('equal',adjustable='box');ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values():spine.set_linewidth(.65);spine.set_color('#787878')
    lab='bcde'[ix]
    suffix=' (provisional)' if provisional else ''
    title(ax,lab,f'{event.split("_")[0]}  {name}{suffix}')
    if ix==0:note='Eligible case; star = HiRISK source location'
    elif ix==1:note='Eligible named glacier; + = summit search point'
    elif ix==2:note='Match and glacier-ice eligibility unconfirmed; + = summit'
    else:note='Five candidate glaciers in risk set; + = summit search point'
    ax.text(0,-.085,note,transform=ax.transAxes,va='top',fontsize=6.7)
    local_info[event]={'projection':f'EPSG:{epsg}','main_or_eligible_candidate_glaciers':mainids,
                       'context_glaciers':list(grids),'locator_lonlat':[float(row.lon),float(row.lat)],
                       'locator_basis':row.loc_basis,'map_extent_km':extent,
                       'display_marker_lonlat':[85.528159,28.288708] if ix==0 else [float(row.lon),float(row.lat)],
                       'display_marker_source':'HiRISK RHA NP3 (28 August 2026)' if ix==0 else row.loc_basis,
                       'satellite':{**satinfo,'file':str(bgpath.relative_to(ROOT)),
                                    'sha256':hashlib.sha256(bgpath.read_bytes()).hexdigest(),
                                    'pixel_shape':list(rgb.shape)}}

f=fig.add_axes([.31,.073,.655,.10]);title(f,'f','Frozen ranks: descriptive only')
for y,event in enumerate(IDS[:3]):
    r=E.loc[event];prov=event.startswith('A11')
    x0,x2=r.pct_B0*100,r.pct_B2*100
    f.plot([x0,x2],[y,y],c='#9B9B9B',lw=1.1,ls='--' if prov else '-')
    f.plot(x0,y,'o',ms=4,mfc='white' if prov else '#6D6D6D',mec='#6D6D6D',mew=.8)
    f.plot(x2,y,'D',ms=4.4,mfc='white' if prov else BLUE,mec=BLUE,mew=.9)
    f.text(x0-2,y,f'{x0:.1f}',ha='right',va='center',fontsize=6.6)
    f.text(x2+1.6,y,f'{x2:.1f}',ha='left',va='center',fontsize=6.6)
amb=[v['B2']*100 for v in PR['ambiguous'][0]['candidates'].values() if isinstance(v,dict)]
f.plot([min(amb),max(amb)],[3,3],color=BLUE,lw=2,alpha=.55)
f.scatter(amb,[3]*len(amb),s=13,marker='D',facecolor='white',edgecolor=BLUE,lw=.7,zorder=3)
f.text(max(amb)+2,3,f'{min(amb):.1f}-{max(amb):.1f}',va='center',fontsize=6.6)
f.set(xlim=(0,110),ylim=(3.6,-.6),xticks=[0,25,50,75,100],yticks=range(4),
      yticklabels=['A1 Langtang Lirung','A3 Suldenferner','A11 Muztagh Ata','A9 Humantay (5 candidates)'])
f.spines[['top','right','left']].set_visible(False);f.tick_params(axis='y',length=0,pad=9,labelsize=7)
f.tick_params(axis='x',length=2,pad=2,labelsize=6.8)
f.axvline(90,c='.6',ls=':',lw=.6,zorder=0)
fig.legend(handles=[Line2D([],[],marker='o',ls='',ms=4,color='#6D6D6D',label='Population (B0)'),
                    Line2D([],[],marker='D',ls='',ms=4,color=BLUE,label='Geometry (B2)')],
           loc='center',bbox_to_anchor=(.215,.027),ncol=2,frameon=False,fontsize=7,handletextpad=.35,columnspacing=1.3)
fig.text(.59,.027,'Within-region percentile (not probability)',fontsize=7,va='center')
fig.text(.06,-.004,'Contains modified Copernicus Sentinel data 2025. Static masks; no change sequence. Humantay range is not a confidence interval.',fontsize=6.5)
save(fig,'Fig4')
(OUTPUT/'Fig4_spatial_provenance.json').write_text(json.dumps({'source':'Original Sentinel-2 L2A RGB crops and cached IceBoost v2 per-glacier masks (RGI 7.0)',
    'mask':'Finite thickness in band 1; approximate ice-mask boundary, not the original RGI polygon',
    'satellite_note':'Real georeferenced RGB pixels; acquisition dates and scene sources recorded per panel. Static masks are not re-delineated from these scenes.',
    'global_map_n':len(U),'local_maps':local_info,'used_grids':used},indent=2,ensure_ascii=False))
print('Fig4 written; grids',len(used),'global risk units',len(U))
