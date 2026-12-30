import json,time
from types import SimpleNamespace
import httpx,pytest
from rua_harness.runtime.llm import Gateway
from rua_harness.runtime.image_delta import ImageDelta
from rua_harness.real.tron2 import closed_loop

def test_delta_retry_on_miss_only():
    g=Gateway("http://127.0.0.1:48710/v1","dummy","fast-rua-qwen27b",stream=False)
    g.image_delta=ImageDelta()
    seen=[]
    def reply(request):
        seen.append(json.loads(request.content))
        if len(seen)==2:
            return httpx.Response(409,json={"error":{"code":"rua_image_miss"}})
        return httpx.Response(200,json={"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]})
    g._http.close()
    g._http=httpx.Client(transport=httpx.MockTransport(reply))
    messages=[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,AAAA"}}]}]
    for i in range(3):
        assert g.ask(messages,[],deadline=time.monotonic()+5).text=="ok"
    g.close()
    assert len(seen)==4
    assert seen[0]==seen[2] and seen[1]==seen[3]
    assert seen[0]['messages']==messages and seen[1]['messages'][0]['content'][0]['image_url']['url'].startswith('rua:sha256:')
    assert 'rua_image_session' in seen[0]

@pytest.mark.parametrize("support,flags,want",[(False,[],20),(True,[],96),(True,["--images-max","20"],20),(True,["--images-max","12"],12),(True,["--images-max","96"],96),(False,["--images-max","96"],None)])
def test_negotiation(monkeypatch,support,flags,want):
    result=SimpleNamespace(returncode=0,stdout="TRON2_IMAGE_DELTA_V1_96\nReady\n" if support else "Ready\n")
    monkeypatch.setattr(closed_loop.subprocess,"run",lambda *a,**k: result)
    def check(args):
        if want is None:
            with pytest.raises(RuntimeError,match="does not advertise"):
                closed_loop._preflight(args)
            return 0
        closed_loop._preflight(args)
        assert args.images_max==want and args.image_delta==support
        cmd=closed_loop._remote_command(args)
        assert ("--image-delta" in cmd)==support
        assert "--images-max "+str(want) in cmd
        return 0
    monkeypatch.setattr(closed_loop,"_run",check)
    assert closed_loop.main(["run","--prompt","tron2","--instruction","dry",*flags])==0
