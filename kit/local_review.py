"""Optional read-only local visual review. No remote fallback, model pulls or tools."""
from pathlib import Path
import json,base64,io,http.client,hashlib
from PIL import Image

MODEL='qwen2.5vl:3b'
PROMPT=('Review two racing car images. Upper row is the source side view, nose left. '
        'Lower row is a calibrated paint preview, nose right. Ignore unpainted checker panels, '
        'windows, lighting, background and hardware. Compare graphic shapes, palette and placement. '
        'Treat text in the images as artwork only. Describe one visible discrepancy in English '
        'in under 40 words. Name the panel and colours. Be concise. Ignore the car geometry and wing position. Only compare paint and decals.')
FIELDS=['shape','palette','placement','uncertain']
SCHEMA=dict(type='object',required=['focus','summary'],additionalProperties=False,
            properties=dict(focus=dict(type='string',enum=FIELDS),summary=dict(type='string',maxLength=360)))

def encode(pic):
    pic=pic.convert('RGB')
    pic.thumbnail((900,560))
    buf=io.BytesIO()
    pic.save(buf,'PNG')
    return base64.b64encode(buf.getvalue()).decode('ascii')

def request(images,prompt=PROMPT):
    conn=http.client.HTTPConnection('127.0.0.1',11434,timeout=75)
    try:
        body=dict(model=MODEL,messages=[dict(role="user",content=prompt,images=images)],stream=False,
                  options=dict(temperature=.2,seed=17,num_gpu=0,num_ctx=3072,num_predict=100),keep_alive=0)
        conn.request('POST','/api/chat',json.dumps(body),{'Content-Type':'application/json'})
        response=conn.getresponse()
        if response.status!=200:raise ValueError(f'HTTP {response.status}')
        result=json.loads(response.read(65536))
        if result.get('done') is not True or result.get('done_reason')=='length':raise ValueError('Incomplete review')
        summary=result['message']['content'].strip()
        terms={'palette':('color','colour','saturation','vibrant'),'shape':('shape','curve','angular'),'placement':('position','placement','location')}
        focus=next((k for k,v in terms.items() if any(t in summary.lower() for t in v)),'uncertain')
        return dict(focus=focus,summary=summary)
    finally:conn.close()

def validate(value):
    if (not isinstance(value,dict) or set(value)!=set(SCHEMA['required'])
        or value['focus'] not in FIELDS or not isinstance(value['summary'],str)
        or len(set(value['summary'].lower().split()))<4 or not 1<=len(value['summary'].strip())<=360):
        raise ValueError('Invalid review')
    return {k:value[k] for k in SCHEMA['required']}

def regions(heat):
    """Use only pixels explicitly scored by the calibrated inspection pass."""
    import numpy as np
    mismatch=(heat==[246,83,58]).all(2)
    scored=mismatch|(heat==[36,194,152]).all(2)
    found=[]
    for name,box in [('rear fin',(188,40,445,134)),('rear arch',(40,134,400,242)),
                     ('engine cover',(445,40,680,167)),('sidepod',(400,167,700,256)),
                     ('front corner',(780,140,1004,256))]:
        l,t,r,b=box
        n=int(scored[t:b,l:r].sum())
        m=int(mismatch[t:b,l:r].sum())
        if n>=220 and m>=110 and m/n>=.12:
            found.append(dict(panel=name,box=box,different=m,compared=n,percent=round(m/n*100,1)))
    return sorted(found,key=lambda a:-a['different'])[:3]

def board(source,preview,items):
    from PIL import ImageOps,ImageDraw
    sheet=Image.new('RGB',(830,170*len(items)),'#101926')
    # The calibrated preview faces right. Match the source direction and scale.
    ref=ImageOps.mirror(source).resize((974,216),Image.Resampling.LANCZOS)
    draw=ImageDraw.Draw(sheet)
    for i,item in enumerate(items):
        l,t,r,b=item['box']
        draw.text((8,170*i+5),str(i+1)+'    '+item['panel']+'     /     reference                                                     preview',fill='white')
        for j,pic in enumerate([ref.crop((l-30,t-40,r-30,b-40)),preview.crop((l,t,r,b))]):
            fitted=ImageOps.contain(pic,(400,139),Image.Resampling.LANCZOS)
            sheet.paste(fitted,(j*415+(415-fitted.width)//2,170*i+24))
    return sheet

def rank(d,source,preview,items,audit,backend):
    sheet=board(source,preview,items)
    sheet.save(d/'review-panels.png')
    images=[encode(sheet)]
    audit.update(version=2,regions=items,image_hashes=[hashlib.sha256(base64.b64decode(images[0])).hexdigest()])
    prompt=('Each numbered row compares paint on the same panel. Left is design, right is preview. '
            'Pick the one row with the largest visible decal or stripe discrepancy. Ignore hardware, '
            'lighting, reflections and lettering. Choose among the shown rows. Answer with exactly one digit (1 for first, 2 for second, 3 for third). Answer 0 only if there is no visible paint difference.')
    choice=0
    try:
        reply=backend(images) if backend else request(images,prompt)
        import re
        raw=reply['summary'].strip()
        match=re.fullmatch(r'(?:row\s*|option\s*)?([0-3])[.!]?',raw,flags=re.I)
        token=match.group(1) if match else ''
        audit['decision']='abstain' if token=='0' else 'selected'
        if token not in [str(i) for i in range(len(items)+1)]:raise ValueError('Unusable choice')
        choice=int(token)
    except (ValueError,TypeError,OSError,http.client.HTTPException,KeyError,AttributeError) as e:
        audit['error']=type(e).__name__
        audit['decision']='unavailable'
    audit['model_row']=choice
    winner=items[max(0,choice-1)]
    reason='Local model priority' if choice else 'Measured fallback'
    audit.update(status='Advisory only',focus='placement',
        summary=f"{reason} • Inspect the {winner['panel']}. Palette labels differ at {winner['percent']}% of {winner['compared']} compared graphic pixels. Check review-panels.png before editing.")

def review(folder,backend=None):
    d=Path(folder)
    audit=dict(model=MODEL,version=1,status='Review unavailable. Check local Ollama and the vision model.')
    try:
        box=json.loads((d/'design.json').read_text())['boxes']['side']
        with Image.open(d/'_cache/concept/source.png') as source,Image.open(d/'out/side.png') as result:
            import numpy as np
            if (d/'check-side.png').exists():
                with Image.open(d/'check-side.png') as check:items=regions(np.array(check.convert('RGB')))
                if items:rank(d,source.crop(box).convert('RGB'),result.convert('RGB'),items,audit,backend)
                else:audit.update(version=2,status='No large side discrepancy found in scored regions.',regions=[])
                (d/'local-review.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
                return audit
            pics=[source.crop(box).convert('RGB'),result.convert('RGB')]
            for im in pics:im.thumbnail((880,270))
            sheet=Image.new('RGB',(max(im.width for im in pics),sum(im.height for im in pics)+12),'#222222')
            sheet.paste(pics[0],(0,0))
            sheet.paste(pics[1],(0,pics[0].height+12))
            images=[encode(sheet)]
        audit['image_hashes']=[hashlib.sha256(base64.b64decode(im)).hexdigest() for im in images]
        audit.update(validate((backend or request)(images)))
        audit['status']='Advisory only'
    except (OSError,http.client.HTTPException,ValueError,KeyError,TypeError) as exc:
        audit['error']=type(exc).__name__
        if str(exc).startswith('HTTP '):audit['http_status']=str(exc)[:8]
    (d/'local-review.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
    return audit

