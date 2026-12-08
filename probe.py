import json, time, io, zipfile, csv, requests
B="https://api.usaspending.gov"
f={"prime_award_types":["A","B","C","D"],"date_type":"action_date","date_range":{"start_date":"2023-10-01","end_date":"2025-09-30"},"naics_codes":{"require":["23"]}}
r=requests.post(B+"/api/v2/download/awards/",json={"filters":f,"file_format":"csv"},timeout=60); print(r.status_code); j=r.json(); print({k:j.get(k) for k in ("file_name","status_url","file_url")})
st=j["status_url"]
for i in range(120):
    s=requests.get(st,timeout=60).json()
    if s.get("status") in ("finished","failed"): break
    time.sleep(10)
print(json.dumps({k:s.get(k) for k in ("status","total_rows","total_columns","total_size","seconds_elapsed","message")}))
z=zipfile.ZipFile(io.BytesIO(requests.get(s["file_url"],timeout=300).content))
for n in z.namelist():
    print("FILE",n)
    with z.open(n) as fh:
        rd=csv.reader(io.TextIOWrapper(fh,encoding="utf-8"))
        hdr=next(rd); print("COLS",len(hdr)); print("|".join(hdr))
        rows=[next(rd) for _ in range(3)]
        keep=["award_id_piid","total_obligated_amount","base_and_all_options_value","awarding_agency_name","naics_code","primary_place_of_performance_state_code","type_of_set_aside","extent_competed","number_of_offers_received","period_of_performance_start_date","period_of_performance_current_end_date","contracting_officers_determination_of_business_size","solicitation_procedures","type_of_contract_pricing"]
        for row in rows: print({k:row[hdr.index(k)] for k in keep if k in hdr})
        # value counts on a few columns over all rows
        from collections import Counter
        cnt={k:Counter() for k in ["number_of_offers_received","extent_competed","type_of_set_aside","solicitation_procedures"] if k in hdr}
        n_rows=3
        for row in rd:
            n_rows+=1
            for k in cnt: cnt[k][row[hdr.index(k)]]+=1
        print("ROWS",n_rows)
        for k,c in cnt.items(): print(k, c.most_common(12))
