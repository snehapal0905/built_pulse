"""usage: python make_batch.py <batch_dir> code1 code2 ...  -> <batch_dir>/data/villages.geojson"""
import csv, json, re, os, sys, pandas as pd
from shapely import wkt
from shapely.ops import transform
from shapely.geometry import mapping
csv.field_size_limit(10**9)
B=sys.argv[1]; codes=set(sys.argv[2:]); os.makedirs(B+'/data',exist_ok=True); os.makedirs(B+'/outputs',exist_ok=True)
F=[]
for r in csv.DictReader(open('C:/Users/Sneha/Downloads/Census Village Boundary.csv',encoding='utf-8-sig')):
    c=r['VILLAGE_CODE']
    if c in codes and r['STATE_NAME'].upper()=='KERALA':
        nm=r['VILLAGE_NAME'].strip() or 'Town'
        name=re.sub(r'[^A-Za-z0-9]+','_',nm).strip('_')+'-'+c
        F.append({'type':'Feature','geometry':mapping(transform(lambda a,b,z=None:(b,a),wkt.loads(r['WKT']))),'properties':dict(name=name,code=c,village=nm,district=r['DISTRICT_NAME'])})
json.dump({'type':'FeatureCollection','features':F},open(B+'/data/villages.geojson','w')); print(len(F),'villages')
