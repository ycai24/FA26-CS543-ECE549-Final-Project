"""Prepare 50 CC0 HDR-derived perspective source images with disjoint scene families."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

import cv2
import numpy as np

from changedet import synth


def fetch(url):
    request = Request(url, headers={"User-Agent": "CS543-classical-change-detection/1.0"})
    with urlopen(request, timeout=60) as response:
        return response.read()


def perspective(hdr):
    """90-degree pinhole view from an equirectangular panorama; fixed heading."""
    width, height = 768, 512
    y, x = np.mgrid[:height, :width]
    xx, yy = (x-(width-1)/2)/(width/2), -(y-(height-1)/2)/(width/2)
    length = np.sqrt(xx*xx + yy*yy + 1)
    phi, theta = np.arctan2(xx, 1), np.arcsin(yy/length)
    u = ((phi/(2*np.pi)+0.5)*hdr.shape[1]).astype(np.float32)
    v = ((0.5-theta/np.pi)*hdr.shape[0]).astype(np.float32)
    linear = cv2.remap(hdr, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    luma = linear @ np.array([0.0722, 0.7152, 0.2126])  # OpenCV HDR is BGR.
    exposure = 0.18 / max(float(np.exp(np.log(np.maximum(luma, 1e-6)).mean())), 1e-6)
    linear = np.maximum(linear * exposure, 0)
    mapped = np.power(linear/(1+linear), 1/2.2)
    return np.rint(np.clip(mapped,0,1)*255).astype(np.uint8)


def prepare_one(job):
    item, root = job
    folder = root/'sources'/item['split'];folder.mkdir(parents=True,exist_ok=True)
    cache = root/'hdr';cache.mkdir(exist_ok=True)
    metadata_path = cache/(item['id']+'.json')
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else json.loads(fetch('https://api.polyhaven.com/files/'+item['id']))
    metadata_path.write_text(json.dumps(metadata,indent=2))
    entry = metadata['hdri']['1k']['hdr']
    path = cache/(item['id']+'.hdr')
    if not path.exists():path.write_bytes(fetch(entry['url']))
    blob = path.read_bytes()
    if hashlib.md5(blob).hexdigest()!=item.get('source_md5',entry['md5']):
        raise ValueError('HDR checksum mismatch: '+item['id'])
    hdr=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    if hdr is None or not np.isfinite(hdr).all():raise ValueError('Invalid HDR '+item['id'])
    rendered=perspective(hdr)
    output=folder/(item['id']+'.png')
    cv2.imwrite(str(output),rendered)
    print('Prepared',item['id'],flush=True)
    return dict(item,source_url=entry['url'],source_md5=entry['md5'],
                rendered_sha256=hashlib.sha256(output.read_bytes()).hexdigest())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('data/final_polyhaven'))
    p.add_argument('--manifest',type=Path,default=Path('experiments/polyhaven50_sources.json'))
    a=p.parse_args();a.data.mkdir(parents=True,exist_ok=True)
    entries=json.loads(a.manifest.read_text())
    with ThreadPoolExecutor(max_workers=2) as pool:
        records=list(pool.map(prepare_one,[(item,a.data) for item in entries]))
    families=[x['id'].split('_')[0] for x in records]
    assert len(set(families))==len(records)
    (a.data/'source_splits.json').write_text(json.dumps(dict(records=records,
      license_url='https://polyhaven.com/license',projection='90 degree pinhole, heading 0',
      tone_mapping='log-average exposure to 0.18, Reinhard, gamma 1/2.2'),indent=2))
    for split,n,seed in [('development',12,543),('test',24,1543)]:
        if not (a.data/split/'manifest.json').exists():
            synth.generate(a.data/split,n_pairs=n,which='all',src_dir=a.data/'sources'/split,
                           cfg=synth.GenConfig(seed=seed),verbose=True)


if __name__=='__main__':main()
