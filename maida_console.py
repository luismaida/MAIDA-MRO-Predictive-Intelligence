
"""Presentation and selection controls for MAIDA's operations workspace."""
import html
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

def apply_console_theme():
    st.markdown("""<style>
    :root {color-scheme:dark}
    .stApp,[data-testid="stAppViewContainer"],[data-testid="stHeader"] {background:#080f17;color:#e8f1f7}
    [data-testid="stMainBlockContainer"] {padding:1.7rem 2rem 3rem;max-width:1900px}
    [data-testid="stSidebar"] {background:#101b27;border-right:1px solid #3b5267}
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap:.65rem}
    h1,h2,h3,h4 {color:#eef6fb;letter-spacing:-.02em}
    h3 {font-size:1.15rem!important}
    [data-testid="stCaptionContainer"] p {color:#b1c3d2;line-height:1.45}
    [data-testid="stMetric"] {background:#101e2c;border:1px solid #3b5267;border-top:2px solid #58d5e8;border-radius:3px;padding:12px 14px}
    [data-testid="stMetricLabel"] p {color:#b9cedc;font-size:.78rem;white-space:normal;line-height:1.3}
    [data-testid="stMetricLabel"] {min-height:2.2rem}
    [data-testid="stMetricValue"] {color:#eaf7ff;font-family:Consolas,monospace;font-size:clamp(1.35rem,2vw,2rem)}
    [data-testid="stForm"],[data-testid="stExpander"] {background:#101b27;border:1px solid #3b5267;border-radius:3px}
    [data-testid="stForm"] {padding:12px}
    .stButton button,.stDownloadButton button,.stFormSubmitButton button {border-radius:3px;min-height:2.6rem;background:#152c3d;border:1px solid #72a4b8;color:#e9f7fc;font-weight:600}
    .stFormSubmitButton button {background:#63d5e6;color:#06131c;border-color:#63d5e6}
    .stButton button p,.stDownloadButton button p,.stFormSubmitButton button p {color:inherit}
    .stButton button:hover,.stDownloadButton button:hover {background:#21465b;border-color:#77dbe9;color:#fff}
    .stFormSubmitButton button:hover {background:#a3edf5;color:#06131c}
    button:focus-visible,input:focus-visible,[role="tab"]:focus-visible,a:focus-visible,[role="slider"]:focus-visible {outline:3px solid #9fe8f4!important;outline-offset:3px}
    [data-baseweb="tab-list"] {gap:0;border-bottom:1px solid #3b5267}
    [data-baseweb="tab"] {padding:14px 18px;color:#b9cedc}
    [data-baseweb="tab"][aria-selected="true"] {color:#9fe8f4;background:#122838}
    [data-testid="stDataFrame"],[data-testid="stTable"] {border:1px solid #3b5267;border-radius:3px}
    [data-testid="stAlert"] {border-radius:3px}
    .maida-topbar {display:flex;justify-content:space-between;gap:12px;align-items:center;border-bottom:1px solid #3b5267;padding:0 0 16px;margin-bottom:16px}
    .maida-brand {font-size:24px;font-weight:750;letter-spacing:.12em;color:#eefaff}
    .maida-sub {color:#afc6d6;font-size:11px;letter-spacing:.14em;margin-top:5px}
    .maida-badge {border:1px solid #91703c;background:#2b2419;color:#f5cf8b;padding:6px 10px;font:11px Consolas,monospace;white-space:nowrap}
    .maida-panel-label {color:#8cd7e6;font:11px Consolas,monospace;letter-spacing:.12em;border-bottom:1px solid #3b5267;padding:8px 0;margin-bottom:12px}
    .stApp a {color:#9fe8f4}
    hr {border-color:#3b5267}
    @media(max-width:750px) {[data-testid="stMainBlockContainer"] {padding:1rem}.maida-topbar{flex-wrap:wrap}}
    @media(prefers-reduced-motion:reduce) {*,*::before,*::after {animation:none!important;transition:none!important}}
    </style>""",unsafe_allow_html=True)

def render_console_header():
    st.markdown('<div class="maida-topbar"><div><div class="maida-brand">MAIDA</div><div class="maida-sub">MRO / OPERATIONS INTELLIGENCE</div></div><div class="maida-badge">SYNTHETIC SCENARIO / RESEARCH</div></div>',unsafe_allow_html=True)

def render_operations_summary(inputs, prediction, total_demand, available_capacity, days):
    st.caption('ACTIVE SCENARIO / '+inputs['aircraft_model']+' / SYNTHETIC DATA')
    a,b,c,d=st.columns(4)
    a.metric('Expected findings',f'{prediction:.0f}')
    b.metric('Additional demand (MH)',f'{total_demand:,.1f}')
    coverage=min(100.0,100.0*available_capacity/total_demand) if total_demand>0 else 100.0
    c.metric('Planning capacity coverage',f'{coverage:.1f}%')
    d.metric('Illustrative days beyond window',str(days) if days is not None else 'N/A')
    detail='Duration undefined: no daily capacity.' if days is None else (f'{days} additional capacity days under current TAT assumptions.' if days>0 else 'Demand fits the assumed TAT window.')
    st.caption(detail+' Planning and TAT use separate staffing inputs. No operational delay prediction.')

def _select_ata_from_table():
    event=st.session_state.get('console_ata_objects',{})
    rows=event.get('selection',{}).get('rows',[])
    codes=st.session_state.get('_console_visible_ata',[])
    if rows and 0 <= rows[0] < len(codes):
        st.session_state['maida_aircraft_ata']=codes[rows[0]]

def render_aircraft_workspace(ata_view, aircraft_model, names):
    st.caption('Select an ATA in the object list or system selector. The aircraft and inspector use the same forecast. Amber indicates a per-ATA capacity gap, not aircraft safety risk.')
    objects, scene, inspector=st.columns([1.05,1.7,1.1],gap='medium')
    with objects:
        st.markdown('<div class="maida-panel-label">01 / ATA OBJECTS</div>',unsafe_allow_html=True)
        ranking=st.selectbox('Prioritize by',['Additional workload','Expected findings','Per-ATA gap'],key='console_ranking')
        gaps_only=st.checkbox('Show only capacity gaps',key='console_gaps_only')
        sort_column={'Additional workload':'Estimated additional MH','Expected findings':'Expected findings','Per-ATA gap':'Potential capacity gap (MH)'}[ranking]
        view=ata_view.sort_values(sort_column,ascending=False,kind='stable').copy()
        if gaps_only:
            view=view[view['Potential capacity gap (MH)']>0]
        codes=view['ATA'].str.extract(r'^ATA (\d+)',expand=False).tolist()
        display=pd.DataFrame({
            'ATA':codes,
            'MH':view['Estimated additional MH'].to_numpy(),
            'Gap MH':view['Potential capacity gap (MH)'].to_numpy(),
        })
        st.session_state['_console_visible_ata']=codes
        st.dataframe(display,hide_index=True,use_container_width=True,
            key='console_ata_objects',on_select=_select_ata_from_table,
            selection_mode='single-row',height=280)
        st.caption('Click a row to inspect its system. Sorting and filtering change this list only.')
        if not codes:
            st.info('No per-ATA gaps under the current capacity assumption. All systems remain available in the selector.')
        selected=st.selectbox('Inspect system',list(names),
            format_func=lambda code:'ATA '+code+' / '+names[code],key='maida_aircraft_ata')
    row=ata_view.loc[ata_view['ATA'].str.startswith('ATA '+selected+' ')].iloc[0]
    total=float(ata_view['Expected findings'].sum())
    share=100*float(row['Expected findings'])/total if total else 0.0
    gap=float(row['Potential capacity gap (MH)'])
    accent='#efbd70' if gap>0 else '#63d5e6'
    status='CAPACITY GAP' if gap>0 else 'WITHIN PER-ATA CAPACITY'
    with scene:
        st.markdown('<div class="maida-panel-label">02 / AIRCRAFT SYSTEM VIEW</div>',unsafe_allow_html=True)
        svg=f"""<!doctype html><html><head><meta charset="utf-8"><style>
        body{{margin:0;background:#09131e;color:#c7dce7;font-family:Consolas,monospace}}
        .hud{{padding:12px 16px;border:1px solid #3b5267;display:flex;justify-content:space-between;font-size:11px}}
        svg{{display:block;width:100%;height:410px;background:radial-gradient(ellipse at center,#153047 0%,#09131e 72%)}}
        </style></head><body><div class="hud"><span>{html.escape(str(aircraft_model))} / ATA {selected}</span><span style="color:{accent}">{status}</span></div>
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 520" role="img" aria-label="Aircraft schematic, selected ATA {selected}. Indicative system area, not a defect location.">
        <defs><pattern id="grid" width="40" height="40" patternUnits="userSpaceOnUse"><path d="M40 0H0V40" fill="none" stroke="#29475d" stroke-width=".6"/></pattern></defs>
        <rect width="600" height="520" fill="url(#grid)"/>
        <g fill="none" stroke="#315369" stroke-width="1"><circle cx="300" cy="265" r="215"/><circle cx="300" cy="265" r="155" stroke-dasharray="4 9"/><path d="M300 10V510M40 265H560" stroke-dasharray="4 8"/></g>
        <g fill="#1a3348" stroke="#a2bdce" stroke-width="2" stroke-linejoin="round">
        <path d="M278 224 L99 311 L89 338 L278 287 Z M322 224 L501 311 L511 338 L322 287 Z"/>
        <path d="M284 412 L223 458 L220 478 L293 450 Z M316 412 L377 458 L380 478 L307 450 Z"/>
        <path d="M300 42 C271 61 272 104 272 149 L276 359 Q281 422 293 466 Q300 481 307 466 Q319 422 324 359 L328 149 C328 104 329 61 300 42 Z"/>
        </g><g fill="{accent}" fill-opacity=".45" stroke="{accent}" stroke-width="3">{SHAPES[selected]}</g>
        <g fill="#d6e8f1" font-size="12"><text x="20" y="25">SYSTEM ASSOCIATION</text><text x="20" y="500">TOP VIEW / SCHEMATIC / NOT TO SCALE</text></g>
        </svg></body></html>"""
        components.html(svg,height=452,scrolling=False)
        st.caption('Cyan = selected system without a per-ATA gap. Amber = selected system with a per-ATA gap. Systems can extend across multiple areas.')
    with inspector:
        st.markdown('<div class="maida-panel-label">03 / SYSTEM INSPECTOR</div>',unsafe_allow_html=True)
        st.markdown('**ATA '+selected+' / '+names[selected]+'**')
        st.metric('Selected ATA findings',f"{float(row['Expected findings']):,.1f}")
        st.metric('Selected ATA additional MH',f"{float(row['Estimated additional MH']):,.1f}")
        st.metric('Selected ATA capacity gap (MH)',f'{gap:,.1f}')
        st.metric('Selected ATA demand share',f'{share:.1f}%')
        st.progress(min(1.0,max(0.0,share/100)),text='Share of estimated findings')
    with st.expander('System interpretation and forecast table',expanded=False):
        st.info(NOTES[selected])
        st.caption('Gap uses the available-per-ATA contingency input in Detailed Analysis. Shared staffing allocation is calculated separately. No defect locations or airworthiness states are predicted.')
        st.dataframe(ata_view,hide_index=True,use_container_width=True)

SHAPES = {'21': '<rect x="274" y="176" width="52" height="174" rx="20"/>', '25': '<rect x="283" y="108" width="34" height="268" rx="16"/>', '27': '<path d="M274 270 L96 324 L100 338 L277 296 Z M326 270 L504 324 L500 338 L323 296 Z M280 425 L223 466 L230 477 L288 450 Z M320 425 L377 466 L370 477 L312 450 Z"/>', '29': '<path d="M292 190 L308 190 L308 261 L431 306 L424 319 L308 282 L308 399 L292 399 L292 282 L176 319 L169 306 L292 261 Z"/>', '32': '<circle cx="300" cy="140" r="15"/><circle cx="267" cy="308" r="18"/><circle cx="333" cy="308" r="18"/>', '53': '<path d="M300 42 C271 61 272 104 272 149 L276 359 Q281 422 293 466 Q300 481 307 466 Q319 422 324 359 L328 149 C328 104 329 61 300 42 Z"/>'}
NOTES = {'21': 'Air conditioning equipment and distribution extend across several areas. The central area is indicative only.', '25': 'Equipment and furnishings are represented by the cabin area; their actual locations depend on aircraft configuration.', '27': 'Flight controls include wing and tail surfaces plus distributed control equipment. This is not a finding location.', '29': 'Hydraulic equipment and lines extend across the aircraft. The highlighted areas are indicative only.', '32': 'Landing gear includes nose and main gear. Markers indicate general areas, not exact installation positions.', '53': 'Fuselage structure is represented by the body outline. Findings are not localized by this model.'}
