from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import hashlib,importlib.util,io,json,re,sys,traceback,os

PRIVATE=Path(sys.argv[1])
GROUP=sys.argv[2]
REPO=Path("__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-results-pipeline-run-04b7c9e")
R1=Path("__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-integrator-r1-20261211/isic/scripts")
EVID=Path("__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-coordination/evidence")
RECORD=Path("__PIXTRA_DRIVE_ROOT_82179DA17054__/isic2017-data/records")
FMT=EVID/"results_pipeline_20261123_CI_BRACKETS/format_ci_brackets.json"
R5=RECORD/"case_figure_p3style_afe7c9c_20261124T232828Z/export/isic/scripts"
A8=RECORD/"a8_figure_p3style_2e28f06_20261124T223519Z/export/isic/scripts"
CASE=RECORD/"case_figure_p2_aa84f65"
PREP=RECORD/"case_figure_p2_prep_aa84f65/upload_inputs"
A8PACK=RECORD/"a8_figure_p2_f6ff535b1946"
TEST_RELEASE=EVID/"20261120-155209Z_RESULTS_RELEASE_ISIC_test_opening"
BUILD=Path("__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/__PIXTRA_PRIVATE_WORK_NAME_68D59D47E317__/pixtra_r1_20261211/values_qa_schematics_20261212T110056Z")
RP=Path("__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-results-pipeline-20261119/artifacts/rp_out/20261124T233119Z_ALL13_CIBR_CAP_STYLE_F5A")
STYLE="29a63277457342e211844a55205a8522d578d1ad1cb41f84cd2491522589cfe4"
FG="5e40ede4b5e3721c9d177fd508b5457977b8e960f1228d86e4d7f3d1a1cbc44e"
CASEPIN="4093b9fa805e8487ad7232c34ad7229c700ee29e2405eb524bb8c1f54e8ed7f0"
A8PIN="2cdfb8212a0bc9675aa0ae72beba8b4cb0448e27b654f204eba09dc44c9307ec"
MANPINS=[
("20261121T134521Z_RESULTS_RELEASE_CXR_attribution","2ac53c8f3099b26b53d127b3a6d3bae523aa39b2893d86c403f03ad1066c42ab"),
("20261120T150719Z_RESULTS_RELEASE_CXR_c3agg","84d55b9be96ea4cbcff3d3b67c3ccd032482b99d5e8c709292ab41d11f6bae41"),
("20261120T210720Z_RESULTS_RELEASE_ISIC_attribution","e3eaa0646ba91de39787a52a19c46f0f24e980ddb4758789ee37bdf37448dcd0"),
("20261121T182233Z_RESULTS_RELEASE_ISIC_newtrain_seeds123","89f99f31ca71198d16626157eeac13c0831edf10c57a3d15a4a14fe39f1f4384"),
("20261120-155209Z_RESULTS_RELEASE_ISIC_test_opening","7853097c1d3ceef172b4b75c2e747605a0f9f7611846ba944348d621dc282378"),
]
INFO={
"3":("fig_attr_benchmark_isic.pdf","dca1f6e313fbab09bba47a3f007de80bd37d65b6db0147bbe233e31aa7936966",1.292),
"4":("fig_isic_cases_two_main.pdf","65eb35e57f8a8760fdf191b13cd624393219a6a93c713467726b62c9823cf502",1.082),
"S2":("fig_isic_rho.pdf","a7854bf003546fed4a414db87dac85e3e3b5fbdd3ab975266fcb38a1c1640d43",1.018),
"S3":("fig_isic_selection.pdf","bac3dc994073aa8368915b601ba8c1aa42b73c5abbe037baec769bfa5e684aee",1.292),
"S5":("fig_isic_cases_four_supplement.pdf","f5140d1609e091a731dc77a1683d21ff3a86f028513b6936667d59b4fbf81d5b",1.292),
"S6":("fig_cxr_rho.pdf","d3ca07ca0406ffa032bb82dd1fd69a307e2f3cb5304971b31c21282e782c34c1",1.018),
"S7":("fig_attr_benchmark_cxr.pdf","8353e20b13ce8d16a710ba1dde00a002d17c6330b26480b7f50d64e2afb38f1d",1.292),
"S8":("fig_cxr_grids.pdf","7337fa5a9d189332302cf90536676db1ae1dc25cc5886517422c7a3e94131b2a",1.298),
}
def sha(data):return hashlib.sha256(data).hexdigest()
def check(path,pin):
    result=path.read_bytes()
    if sha(result)!=pin: raise ValueError("input pin changed "+path.name)
    return result
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m
    spec.loader.exec_module(m)
    return m
def replace(s,old,new):
    if s.count(old)!=1: raise ValueError("layout anchor changed")
    return s.replace(old,new)
@contextmanager
def module_setting(mod,key,value):
    old=getattr(mod,key)
    setattr(mod,key,value)
    try:yield
    finally:setattr(mod,key,old)
def save(path,data):
    with path.open("xb") as f:f.write(data)
def styled(source,where,factor,pin):
    s=check(source,pin).decode("utf-8").replace("\r\n","\n")
    s=replace(s,'# 7.37, 6.80, 6.24 pt','# 7.37, 6.80, 6.24 pt\nSIZE = {role: size * '+str(factor)+' for role, size in SIZE.items()}')
    save(where,s.encode("utf-8"))
def source_before(id):
    name,pin,_=INFO[id]
    inside=BUILD/"article/r1/figures"/name
    path=(RP/"figures"/name if id in ("S2","S6","S8") else
          EVID/"20261124-223521Z_RESULTS_RELEASE_ISIC_a8_figure/results/a8_figure"/name if id=="S3" else inside)
    return check(path,pin)
def catalogue_figures():
    sys.path.insert(0,str(REPO))
    import results_pipeline as pkg
    from results_pipeline import figures,additions as ad,slots_isic,slots_cxr,supp_tables
    from results_pipeline.build import combine
    from results_pipeline.common import CELLS
    from results_pipeline.ledger import Ledger, MISSING
    from results_pipeline.fmt import load_format
    from results_pipeline.release import load_release
    fmt=load_format(FMT)
    check(FMT,"0b9007f0407ef22f027118cd8312996b11680129a3d0ef32c7e8f94528d0e9d3")
    releases=[]
    for name,pin in MANPINS:
        folder=EVID/name
        check(folder/"RELEASE.json",pin)
        releases.append(load_release(folder))
    docs,shas,_=combine(releases)
    led=Ledger(docs,shas,fmt)
    keys={s.key:s for s in slots_cxr.slots()+slots_isic.slots(1,"full")}
    bank={slot.key:slot for slot in ad.SLOTS}
    def main_slot(k):return led.resolve(keys[k],"results_values.tex")
    def add(k):return led.resolve(ad.value_slot(bank[k]),"r1-figure")
    def no_missing(r):
        def inspect(x):
            if hasattr(x,"status") and x.status==MISSING:
                raise ValueError("required retained figure slot unresolved")
            if isinstance(x,dict):
                for v in x.values():inspect(v)
            elif isinstance(x,(list,tuple)):
                for y in x:inspect(y)
        inspect(r)
        return r
    split=module("r1_original_split",R1/"r1_recorded_pointing_and_displays.py")
    check(R1/"r1_recorded_pointing_and_displays.py","57b559c22e8fa9f211fe2d9072a4a99fbd8202182626d94ff93bb02b5b5fc0d6")
    check(REPO/"results_pipeline/figures.py",FG)
    check(REPO/"results_pipeline/pixtra_style.py",STYLE)
    figdefs={}
    for id, tag,label in (("3","isic","(a) ISIC 2017"),("S7","cxr","(b) Chest radiographs")):
        values=no_missing({head:[(c,m,add(f"{tag}-attr-{metric}-{m}-{c}")) for c in CELLS for m in ad.ATTR_METHODS]
                           for metric,head in supp_tables.ATTR_METRIC_HEADS})
        figdefs[id]=(lambda painter,out,tag=tag,label=label,panel=values:split.render_split(painter,[(tag,(label,panel))],out))
    isic=no_missing({c:[("out of fold",main_slot(f"isic-rho-oof-{c}")),("test, full split",main_slot(f"isic-rho-test-{c}"))] for c in CELLS})
    cxr=no_missing({c:[("out of fold",main_slot(f"geom-{c}"))] for c in CELLS})
    src=ad._src(ad.CXR,"attribution",ad.ATTR_GRIDS)
    grid=figures.grids_matrices(led.docs[src])
    n=no_missing({key:add(f"cxr-attr-grids-n-{'exact' if key=='exact_grid' else 'gradcam'}-{figures.GRIDS_CELL}") for key,_ in figures.GRIDS_PANELS})
    figdefs.update({
        "S2":lambda painter,out:painter.fig_isic_rho(isic,out/"fig_isic_rho",False),
        "S6":lambda painter,out:painter.fig_cxr_rho(cxr,out/"fig_cxr_rho",False),
        "S8":lambda painter,out:painter.fig_cxr_grids(grid,n,out/"fig_cxr_grids",False),
    })
    return pkg,figures,figdefs

def pipe(id,pkg,baseline,render):
    old=source_before(id)
    target=PRIVATE/id
    target.mkdir()
    replay=target/"replay"
    replay.mkdir()
    render(baseline,replay)
    name,pin,factor=INFO[id]
    replay_pdf=replay/name
    print(id,"baseline_byte_parity",sha(replay_pdf.read_bytes())==pin,flush=True)
    changed=target/"working"
    changed.mkdir()
    sk=changed/"pixtra_style.py"
    fk=changed/"figures.py"
    styled(REPO/"results_pipeline/pixtra_style.py",sk,factor,STYLE)
    s=check(REPO/"results_pipeline/figures.py",FG).decode()
    if id in ("3","S7"):
        s=replace(s,"bottom, gap_r = 6.2, 1.6","bottom, gap_r = 8.0, 1.6")
    elif id=="S8":
        old="h = 0.6 + len(notes) * LINE_MM + 1.0 + 3.2 + 0.8 + side + 2.0 + 1.8 + 6.0 + 0.6"
        new="h = 0.6 + len(notes) * LINE_MM + 0.7 + 3.5 + 0.6 + side + 1.7 + 1.8 + 6.0 + 0.6"
        s=replace(s,old,new)
        # Actual existing axes and chip positions remain the same.
    save(fk,s.encode())
    style=module("r1_private_pipeline_style_"+id,sk)
    with module_setting(pkg,"pixtra_style",style):
        revised=module("results_pipeline._r1_font_"+id,fk)
    out=target/"candidate"
    out.mkdir()
    render(revised,out)
    candidate=out/name
    if not candidate.is_file():raise ValueError("candidate missing")
    print(id,"candidate",sha(candidate.read_bytes()),flush=True)

def case_args(model):
    h=("7ef5dbc5546dd290fe025ee743fe0749ea151234754255b6ae95971d3b4723bd",
       "6290b08ef74eed611f902ca02259e0fe19effb8b47ab00062c41775b0c2aa1f4",
       "e8b7b4d085e2fa1b0123c48ac16c820cd354cfb5be9ec45c81eebb6dd0ff4a41",
       "9f4602e429dfc0782f504e897ef61af141b40abcbcc7aa893fa5326ddbe80826")
    paths=PREP/"CASE_FIGURE_RULE.json",PREP/"CASE_LICENCE_TABLE.json",CASE/"CASE_FIGURE_SELECTION.json",CASE/"CASE_FIGURE_PANELS.npz"
    for p,pin in zip(paths,h):check(p,pin)
    return model.load_inputs(SimpleNamespace(rule=str(paths[0]),table=str(paths[1]),selection=str(paths[2]),
                 panels=str(paths[3]),expect_rule_sha256=h[0],expect_table_sha256=h[1],expect_selection_sha256=h[2]))

def a8_args(model):
    record=TEST_RELEASE/"artifacts/frozen/FIGURE_SELECTION_RECORD.json"
    sel=A8PACK/"A8_FIGURE_SELECTION.json"
    panels=A8PACK/"A8_FIGURE_PANELS.npz"
    p1="019c3bbbf8c93fd0686b8cd4adc18c4eb233fd0482ad252ea782e0d60e60ded6"
    p2="e6f9c5e211c8523506df42810c6f6816379054ae148759b68cf9b3607d3a473e"
    for p,pin in ((record,p1),(sel,p2),(panels,"548c1568b2a5c22d1bfe8a63fba143652993bc06157b9e44d79b0add2623819d")):
        check(p,pin)
    return model.load_inputs_a8(SimpleNamespace(a8_record=str(record),selection=str(sel),panels=str(panels),
                                                expect_a8_sha256=p1,expect_selection_sha256=p2))

def cases(id):
    old=source_before(id)
    target=PRIVATE/(id+"-tall4")
    target.mkdir()
    export=A8 if id=="S3" else R5
    code=export/"case_figure_render.py"
    pin=A8PIN if id=="S3" else CASEPIN
    s=check(code,pin).decode("utf-8").replace("\r\n","\n")
    native=module("pixtra_style",export/"pixtra_style.py")
    check(export/"pixtra_style.py",STYLE)
    raw=module("original_case_"+id,code)
    if id=="S3":
        pack=a8_args(raw)
        fn=lambda m:m.render_a8(pack)
    else:
        pack=case_args(raw)
        if id=="4":
            runner=R1/"r1_render_two_case.py"
            check(runner,"84fe45f604bbd4954cdfb6c32f1a95c88acc503a5cee656652b9da625c838265")
            two=module("original_two_case",runner)
            chosen=two.pair(pack["chosen"],raw.CF.STRATA,raw.AGREE)
            fn=lambda m:two.render_board(m,pack,chosen)
        else:
            fn=lambda m:m.render(pack)
    name,oldpin,factor=INFO[id]
    check(PRIVATE/id/(name+".replay"),oldpin)
    w=target/"working/isic/scripts"
    w.mkdir(parents=True)
    wk=w/"pixtra_style.py"
    styled(export/"pixtra_style.py",wk,factor,STYLE)
    if id=="S3":
        s=replace(s,"S2_LEFT, S2_TOP = 20.4, 10.6","S2_LEFT, S2_TOP = 33.1, 11.8")
        s=replace(s,"S2_TAB_W = 6.0","S2_TAB_W = 15.5")
        s=replace(s,'tab = _wrap(CELL_NAME[c], th - 1.0, weight="bold")',
                  'horizontal = S.text_width_mm(max(CELL_NAME[c].split(), key=lambda t: S.text_width_mm(t)), PT, "bold") > th - 1.0\n            tab = _wrap(CELL_NAME[c], (S2_TAB_W if horizontal else th) - 1.0, weight="bold")')
        s=replace(s,'ha="center", va="center", rotation=90,\n                    fontsize=PT, fontweight="bold", color=S.WHITE',
                  'ha="center", va="center", rotation=0 if horizontal else 90,\n                    fontsize=PT, fontweight="bold", color=S.WHITE')
    elif id=="4":
        s=replace(s,"TILE, THUMB, TEAL_GAP, VIOLET_GAP = 17.0, 14.0, 9.6, 12.4",
                  "TILE, THUMB, TEAL_GAP, VIOLET_GAP = 15.7, 13.4, 10.1, 13.4")
    else:
        s=replace(s,"TILE, THUMB, TEAL_GAP, VIOLET_GAP = 17.0, 14.0, 9.6, 12.4",
                  "TILE, THUMB, TEAL_GAP, VIOLET_GAP = 17.0, 14.0, 8.0, 7.0")
    if id=="4":
        s=s.replace("CELL_W, CELL_H = 4.0,", "CELL_W, CELL_H = 4.3,")
        s=replace(s,"        x += 4.4\n","        x += 2.3\n")
    if id=="S5":
        s=s.replace("CELL_W, CELL_H = 4.0,", "CELL_W, CELL_H = 5.2,")
        s=s.replace("    step = THUMB + (2 * TILE + TEAL_GAP - 3 * THUMB) / 2",
                    "    step = max(17.0, THUMB + (2 * TILE + TEAL_GAP - 3 * THUMB) / 2)")
        s=s.replace("_wrap(word, THUMB), S.INK","_wrap(word, step - 0.2), S.INK")
    if id=="S5":
        s=replace(s,"BOARD_W, BOARD_H = S.FULL_W_MM, 114.0","BOARD_W, BOARD_H = S.FULL_W_MM, 135.0")
        s=replace(s," / 2, 48.4"," / 2, 57.0")
        s=s.replace("CELL_W, CELL_H = 5.2, 2.9","CELL_W, CELL_H = 5.2, 3.4")
        s=replace(s,"yt = y + S.BAND + 3.4","yt = y + S.BAND + 12.0")
        s=replace(s,'ym - 1.0, [_fit(t, TEAL_GAP - 0.4)','yt - 3.9, [_fit(t, 16.6)')
        s=replace(s,'ym - 1.0,\n           [_fit(t, VIOLET_GAP - 0.4)','yt - 3.9,\n           [_fit(t, 17.4)')
    if id=="S5":
        s=replace(s,'        _legend(cv, BOARD_LEFT, y0 + 2.9, [\n            ("text", None, f"Features: {abbr}"),\n',
                  '        _legend(cv, BOARD_LEFT, y0 + 3.1, [("text", None, f"Features: {abbr}")], BOARD_W - 0.4)\n        _legend(cv, BOARD_LEFT, y0 + 6.2, [\n')
    if id=="S5":
        s=replace(s,"x2 + TILE + VIOLET_GAP / 2, yt - 3.9","x2 + TILE + VIOLET_GAP / 2 - 4.5, yt - 3.9")
        s=replace(s,"_wrap(word, step - 0.2), S.INK","([_fit(word, step + 3.0)] if k == 0 else _wrap(word, step - 0.2)), S.INK")
    save(w/"case_figure_render.py",s.encode("utf-8"))
    style=module("pixtra_style",wk)
    modified=module("r1_private_case_"+id,w/"case_figure_render.py")
    result,svg=fn(modified)
    save(target/name,result)
    # SVG by-products remain inside the private tree.
    save(target/(name.removesuffix(".pdf")+".svg"),svg)
    print(id,"candidate",sha(result),flush=True)

def trouble(id,error):
    tb=traceback.extract_tb(error.__traceback__)
    for frame, at in traceback.walk_tb(error.__traceback__):
        if frame.f_code.co_name == "_fit":
            v=frame.f_locals
            x=frame.f_globals["S"].text_width_mm(v["s"],v["size"],v["weight"])
            print(id,"fit_mm required",round(x,3),"available",round(v["w"],3),flush=True)
        if frame.f_code.co_name in ("_legend","_flow","_rule_block"):
            v=frame.f_locals
            print(id,frame.f_code.co_name,"geometry", {k:round(v[k],2) for k in ("x","y","w","right","y_max","yb") if isinstance(v.get(k),(float,int))},flush=True)
    print(id,"STOP",type(error).__name__," ".join(f"{Path(x.filename).name}:{x.lineno}:{x.name}" for x in tb[-4:]),flush=True)
    log=PRIVATE/(GROUP+"_private_errors.log")
    with log.open("a",encoding="utf-8") as stream:traceback.print_exception(error,file=stream)
if GROUP=="pipe":
    try:
        pkg,original,defs=catalogue_figures()
    except Exception as e:
        trouble(GROUP,e)
        raise SystemExit(1)
    for id,fn in defs.items():
        try:pipe(id,pkg,original,fn)
        except Exception as e:trouble(id,e)
else:
    # Each case invocation has a fresh module environment for the accepted source tree.
    try:cases(GROUP)
    except Exception as e:trouble(GROUP,e)

