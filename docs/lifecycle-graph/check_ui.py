"""Optional offline browser checks. Run with python3 check_ui.py [--channel chrome]."""
import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright


URL = Path(__file__).with_name("index.html").as_uri()

# Exercise actual DOM controls. Suppress bulk history writes only inside the layout loop.
CHECK_GRAPHS = """(extractions) => {
  const saved = persistTrace, failures = [];
  const check=(pass,msg)=>{if(!pass)failures.push(chosen.id+' '+msg)};
  let quotes=0,graphs=0,compact=0;
  persistTrace=()=>{};
  try{
    for(const g of ready){
      s={...s,id:g.id,e:'0',focus:'',dir:''};
      chosen=g;
      story(g);
      const root=$('dag');
      graphs++;
      if(root.querySelector('.miniEdge'))compact++;
      check(document.documentElement.scrollWidth<=window.innerWidth,'page overflow');
      check(root.querySelectorAll('[data-edge]').length===g.edges.length,'edge count');
      const bounds=root.getBoundingClientRect();
      const elements=[...root.querySelectorAll('button')];
      const boxes=elements.map(x=>x.getBoundingClientRect());
      for(const [i,box] of boxes.entries()){
        check(box.left>=bounds.left && box.right<=bounds.right+1 && box.bottom<=bounds.bottom+1,'clipped '+i);
        check(elements[i].scrollWidth<=elements[i].clientWidth+1,'text overflow '+i);
        for(const prev of boxes.slice(0,i)){
          const dh=Math.min(box.bottom,prev.bottom)-Math.max(box.top,prev.top);
          const dw=Math.min(box.right,prev.right)-Math.max(box.left,prev.left);
          check(dh<1 || dw<1,'overlap '+i+' by '+dw+'x'+dh);
        }
      }
      for(const line of root.querySelectorAll('svg g path[stroke]')){
        const base=root.querySelector('svg').getBoundingClientRect();
        const nodes=boxes.slice(0,g.nodes.length);
        let hit=false;
        for(let at=4;at<line.getTotalLength();at+=4){
          const pt=line.getPointAtLength(at), x=pt.x+base.x, y=pt.y+base.y;
          if(nodes.some(b=>x>b.left+1&&x<b.right-1&&y>b.top+1&&y<b.bottom-1)){hit=true;break}
        }
        check(!hit,'line through node');
      }
      if(!extractions)continue;
      const raw=JSON.parse(document.querySelector('.extract pre').textContent);
      for(const key of ['id','nodes','edges','limit']){
        check(JSON.stringify(raw[key])===JSON.stringify(extractions[g.id][key]),'extraction '+key);
      }
      for(const [i,e] of g.edges.entries()){
        root.querySelector('[data-edge="'+i+'"]').click();
        const blocks=[...document.querySelectorAll('#proof blockquote')];
        check(blocks.length===e.refs.length,'quote count');
        for(const [j,ref] of e.refs.entries()){
          quotes++;
          check(blocks[j]?.textContent===ref.quote,'quote '+i);
          const detail=blocks[j]?.parentElement.querySelector('details p');
          check((detail||blocks[j])?.textContent===g.texts[ref.field],'context '+i);
        }
      }
    }
  } finally {persistTrace=saved}
  return {graphs,compact,quotes,failures};
}"""


def check(browser):
    page = browser.new_page(viewport={"width": 1440, "height": 900}, offline=True)
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.set_default_timeout(3500)
    page.goto(URL)
    assert page.locator("#story").is_visible()
    g = page.evaluate("chosen")
    page.locator('#dag [data-edge="1"]').first.click()
    assert page.locator("#proof blockquote").first.text_content() == g["edges"][1]["refs"][0]["quote"]
    page.locator('[data-dir="back"]').click()
    assert page.locator(".traceNote").is_visible()
    page.locator('[data-full]').click()
    assert not page.locator(".traceNote").is_visible()
    page.locator(".sourceFields summary").click()
    assert page.locator(".sourceFields .fields p").all_text_contents() == list(g["texts"].values())
    page.locator(".sourceFields summary").click()
    page.locator(".extract:not(.sourceFields) summary").click()
    assert json.loads(page.locator(".extract pre").inner_text())["id"] == g["id"]
    page.locator('[data-layer="basic"]').click()
    assert page.locator(".basicGraph").is_visible()
    assert page.evaluate("chosen.id") == g["id"]
    page.locator('[data-layer="detail"]').click()
    assert page.locator("#dag").is_visible()
    page.locator('nav [data-mode="all"]').click()
    page.locator("#help").click()
    page.locator("#about button").click()
    page.locator("#q").fill("no-such-graph-in-the-pilot")
    assert page.locator("#flow .empty").is_visible()
    page.locator('[data-reset]').click()
    page.locator("#q").fill(g["id"])
    assert page.locator("#cases button").count() == 1
    page.locator("#reset").click()
    assert page.evaluate("lifecycleBridge.read().ids.length===records.length")
    for state in ["basic", "partial"]:
        key=page.evaluate("state=>records.find(g=>g.state===state)?.id", state)
        if not key:
            page.evaluate("state=>lifecycleBridge.restore('#state='+state)", state)
            assert page.evaluate("lifecycleBridge.read().ids") == []
            assert page.locator("#state").input_value() == state
            assert page.locator("#flow .empty").is_visible()
            page.locator("#reset").click()
            assert page.evaluate("lifecycleBridge.read().ids.length===records.length")
            continue
        page.locator("#state").select_option(state)
        page.locator("#q").fill(key)
        page.locator(f'#cases [data-id="{key}"]').click()
        assert page.locator(".basicGraph").is_visible()
        assert page.locator(".missing").count()==(1 if state=="partial" else 0)
        assert page.locator("#dag").count() == 0
        assert page.evaluate("chosen.edges.length===0 && Object.keys(chosen.texts).length>0")
        page.locator("#reset").click()
    # Each side of the distribution counts records, even if an object occurs twice.
    cause=page.locator(".tagBar[data-tag=cause]").first
    subsystem=cause.get_attribute("data-value")
    cause.click()
    effect=page.locator(".tagBar[data-tag=effect]").first
    obj=effect.get_attribute("data-value")
    effect.click()
    ids=page.evaluate("""([a,b])=>records.filter(g=>g.cause.some(c=>c.subsystem===a)
        && g.effects.includes(b)).map(g=>g.id)""",[subsystem,obj])
    assert ids and page.evaluate("lifecycleBridge.read().ids")==ids
    page.reload()
    assert page.evaluate("lifecycleBridge.read().ids")==ids
    with page.expect_download() as download:
        page.locator("#export").click()
    restored=json.loads(download.value.path().read_text(encoding="utf8"))
    assert [r["id"] for r in restored["records"]]==ids
    assert all("basic" in row and (row["state"]=="ready" or not row["edges"]) for row in restored["records"])
    page.locator("#reset").click()
    if page.locator('[data-page="1"]').count():
        page.locator('[data-page="1"]').click()
        assert page.evaluate("document.querySelector('#cases button').dataset.id===visible.cases[pageSize].id")
        page.locator('[data-page="-1"]').click()
    page.locator('nav [data-mode="all"]').click()
    page.locator("#cross").check()
    assert page.evaluate("visible.picked.every(x=>x.a.group!==x.b.group)")
    page.locator('[data-kind="possible"]').click()
    assert page.evaluate("visible.picked.length && visible.picked.every(x=>x.e.type==='可能')")
    page.locator("#reset").click()
    page.locator('nav [data-mode="all"]').click()

    # Independently reconstruct expected IDs for every band using the raw embedded data.
    bands = page.evaluate("""() => {
      const pairs=new Map();
      for(const g of records)for(const e of g.edges){
        const pair=g.nodes[e.from].group+'-'+g.nodes[e.to].group;
        if(!pairs.has(pair))pairs.set(pair,[]);
        pairs.get(pair).push(g.id);
      }
      return [...pairs];
    }""")
    assert len(bands) == page.locator(".ribbon").count()
    for i, (pair, ids) in enumerate(bands):
        page.locator(".ribbon").nth(i).press("Enter")
        assert page.evaluate("s.a+'-'+s.b") == pair
        assert page.locator("#cases button").evaluate_all("els=>els.map(el=>el.dataset.id)") == list(dict.fromkeys(ids))[:40]
        assert page.evaluate("lifecycleBridge.read().ids") == list(dict.fromkeys(ids))
        assert page.evaluate("visible.picked.length") == len(ids)
    with page.expect_download() as info:
        page.locator("#export").click()
    subset = json.loads(info.value.path().read_text(encoding="utf8"))
    assert [item["id"] for item in subset["matched"]] == ids
    page.locator(".pair").first.click()
    assert page.evaluate("chosen.id") == ids[0]
    page.reload()
    assert page.evaluate("chosen.id") == ids[0]
    page.go_back()
    assert page.locator("#flow").is_visible()
    page.locator("#reset").click()
    print(f"{len(bands)} flow selections, filters, evidence, navigation and export passed")
    # Compare every rendered catalog node against the source field, including
    # the basic layer of already reviewed entries.
    count=page.evaluate("""() => {
      for(const g of records){
        basicStory(g,'');
        for(const side of ['cause','effect']){
          const item=g.basic[side], card=document.querySelector('.basicSide.'+side);
          const quote=card.querySelector('blockquote')?.textContent;
          if(item.field ? (quote!==g.texts[item.field] || quote!==item.text)
                        : (!card.classList.contains('missing') || quote!==undefined)){
            throw new Error('source text mismatch '+g.id+' '+side);
          }
        }
      }
      render();
      return records.length;
    }""")
    print(f"{count} catalog projections checked")
    extractions = {}
    for file in Path(__file__).with_name("extractions").glob("*.jsonl"):
        for line in file.read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            extractions[row["id"]] = row
    for file in Path(__file__).with_name("approved").glob("*.json"):
        row=json.loads(file.read_text(encoding="utf8"))
        extractions[row["id"]]=row["graph"]
    for width in [1440, 1024, 820, 390, 320]:
        page.set_viewport_size({"width": width, "height": 900})
        result = page.evaluate(CHECK_GRAPHS, extractions if width == 1440 else None)
        print(width, result)
        assert not result["failures"], result["failures"]
    assert not errors, errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", help="Use an installed Chrome channel instead of bundled Chromium")
    args = parser.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=args.channel, headless=True)
        try:
            check(browser)
        finally:
            browser.close()
