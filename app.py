import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(page_title='MAIDA | Predictive Maintenance', page_icon='✈️', layout='wide')
st.markdown("""<style>
/* MAIDA Dark Intelligence. Native theme covers canvas tables and charts. */
:root { color-scheme: dark; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
    background: #0b111b; color: #f1f5fa;
}
[data-testid="stMainBlockContainer"] { padding-top: 2.2rem; padding-bottom: 3rem; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { color: #f1f5fa; letter-spacing: -.02em; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
    color: #b6c5d8; line-height: 1.55;
}
[data-testid="stSidebar"] { background: #111c2b; border-right: 1px solid #52657c; }
[data-testid="stForm"], [data-testid="stMetric"], [data-testid="stExpander"] {
    background: #182435; border: 1px solid #52657c; border-radius: 8px;
}
[data-testid="stForm"], [data-testid="stMetric"] { padding: 16px; }
[data-testid="stMetricLabel"] { min-height: 2.8rem; align-items: flex-start; }
[data-testid="stMetricLabel"] p {
    color: #b6c5d8; white-space: normal; overflow: visible;
    text-overflow: clip; line-height: 1.35; font-size: .85rem;
}
[data-testid="stMetricValue"] { color: #f1f5fa; font-size: clamp(1.3rem,2vw,2rem); }
[data-testid="stAlert"] { border: 1px solid currentColor; border-radius: 8px; }
[data-testid="stAlertContainer"] { color: #f1f5fa; }
[data-testid="stAlertContainer"] p { color: inherit; }
[data-testid="stNumberInput"] input, [data-testid="stTextInput"] input,
[data-baseweb="select"] > div, [data-baseweb="popover"], [role="listbox"] {
    background-color: #111c2b; color: #f1f5fa;
}
[data-testid="stNumberInput"] > div, [data-baseweb="select"] > div {
    border-color: #71849b;
}
input::placeholder, textarea::placeholder { color: #b6c5d8; opacity: 1; }
[data-testid="stNumberInput"] button { color: #f1f5fa; background: #24364c; }
.stButton button, .stFormSubmitButton button, .stDownloadButton button {
    background: #67b7ea; color: #0b111b; border: 1px solid #67b7ea;
    border-radius: 6px; font-weight: 700; min-height: 2.75rem;
}
.stButton button p, .stFormSubmitButton button p, .stDownloadButton button p { color: inherit; }
.stButton button:hover, .stFormSubmitButton button:hover, .stDownloadButton button:hover {
    background: #a2d7f7; color: #0b111b; border-color: #a2d7f7;
}
button:disabled { opacity: 1; background: #24364c; color: #b6c5d8; border-color: #71849b; }
button:focus-visible, input:focus-visible, textarea:focus-visible,
[role="combobox"]:focus-visible, [role="slider"]:focus-visible, a:focus-visible,
[data-baseweb="select"]:focus-within {
    outline: 3px solid #a2d7f7 !important; outline-offset: 3px;
}
[data-testid="stDataFrame"], [data-testid="stTable"] { border: 1px solid #52657c; border-radius: 6px; }
[data-testid="stTable"] th { background: #24364c; color: #f1f5fa; }
[data-testid="stTable"] td { color: #f1f5fa; border-color: #52657c; }
.stApp a { color: #a2d7f7; text-decoration: underline; }
hr { border-color: #52657c; }
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after { animation: none !important; transition: none !important; }
}
</style>""", unsafe_allow_html=True)

# MAIDA_SECTION_NAVIGATION
with st.sidebar:
    st.title("MAIDA")
    st.caption("MRO OPERATIONS INTELLIGENCE")
    st.markdown("### Navigation")
    st.markdown(
        "[Overview](#maida-overview)\n\n"
        "[Aircraft intake](#maida-intake)\n\n"
        "[ATA analysis](#maida-ata)\n\n"
        "[Resources and budget](#maida-resources)\n\n"
        "[TAT scenarios](#maida-tat)\n\n"
        "[Staffing alternatives](#maida-options)\n\n"
        "[Demand uncertainty](#maida-risk)\n\n"
        "[Model validation](#maida-validation)"
    )
    st.divider()
    st.info("Run prediction to unlock the scenario sections.")
    st.caption("Synthetic research prototype. Not for operational decisions.")

ROOT=Path(__file__).parent
@st.cache_resource
def load_model(): return joblib.load(ROOT/'model.joblib')
@st.cache_data
def load_data():
    df=pd.read_csv(ROOT/'checks.csv',parse_dates=['induction_date']).sort_values('induction_date').reset_index(drop=True)
    return df
model=load_model(); df=load_data()
@st.cache_resource
def load_ata_model():
    return joblib.load(ROOT/'ata_model.joblib')
ata_model=load_ata_model()
ATA_NAMES={'21':'Air Conditioning','25':'Equipment / Furnishings','27':'Flight Controls','29':'Hydraulic Power','32':'Landing Gear','53':'Fuselage'}

features=['aircraft_model','age_years','flight_cycles','flight_hours','previous_findings','planned_mh']
test=df.iloc[400:]
residuals=test.actual_non_routines.to_numpy()-model.predict(test[features])
qlo,qhi=np.quantile(residuals,[.05,.95])

st.caption('MAIDA / MRO OPERATIONS INTELLIGENCE     •     SKY.AI PROTOTYPE')
st.title('Aircraft Non-Routine Prediction')
st.caption('MAIDA v1.8 · ATA prediction + executive allocation + TAT scenarios + decision optimization · Synthetic research prototype')
st.warning('DEMO — Datos 100% sintéticos. No son datos de Aeroman. No utilizar para decisiones aeronáuticas reales.')
st.markdown('<div id="maida-overview"></div>', unsafe_allow_html=True)
st.subheader('Operations Control Tower')
control_tower = st.empty()
control_tower.info('Run prediction to display the scenario summary.')

scenario_comparison = st.empty()
aircraft_explorer_panel = st.empty()
report_export_panel = st.empty()
history_panel = st.empty()
left,right=st.columns([1,1.35],gap='large')
with left:
    st.markdown('<div id="maida-intake"></div>', unsafe_allow_html=True)
    st.subheader('Aircraft intake')
    with st.form('prediction'):
        aircraft_model=st.selectbox('Aircraft model',['A320-200','A320neo','A321-200','A321neo'])
        age_years=st.number_input('Aircraft age (years)',min_value=0.0,max_value=40.0,value=16.0,step=0.5)
        flight_cycles=st.number_input('Flight cycles',min_value=0,max_value=100000,value=17000,step=500)
        flight_hours=st.number_input('Flight hours',min_value=0,max_value=200000,value=33000,step=500)
        previous_findings=st.number_input('Findings in previous check',min_value=0,max_value=500,value=95,step=1)
        planned_mh=st.number_input('Planned maintenance man-hours',min_value=0,max_value=100000,value=7500,step=100)
        submitted=st.form_submit_button('RUN PREDICTION',use_container_width=True)
    st.caption('Variables conocidas antes del check; los resultados del check no se usan como entradas.')

with right:
    if submitted:
        st.session_state['maida_inputs']=dict(aircraft_model=aircraft_model,age_years=age_years,flight_cycles=flight_cycles,flight_hours=flight_hours,previous_findings=previous_findings,planned_mh=planned_mh)
    if 'maida_inputs' not in st.session_state:
        st.info('Ingresa los datos y presiona RUN PREDICTION para generar el escenario.')
    else:
        row=pd.DataFrame([st.session_state['maida_inputs']])
        prediction=float(model.predict(row[features])[0])
        low=max(0,prediction+qlo); high=max(low,prediction+qhi)
        st.subheader('MAIDA prediction')
        st.info('Resultado de IA basado en datos sintéticos; valida la plausibilidad con especialistas de Planning antes de cualquier uso real.')
        a,b,c=st.columns(3)
        a.metric('Expected non-routines',f'{prediction:.0f}')
        b.metric('Indicative lower bound',f'{low:.0f}')
        c.metric('Indicative upper bound',f'{high:.0f}')
        st.caption('Banda heurística calculada con percentiles 5–95 de errores en los 100 checks sintéticos de prueba. NO es un intervalo estadístico calibrado ni una garantía de cobertura.')
        st.divider()
        st.subheader('Economic scenario — adjustable assumptions')
        mh_per_finding=st.slider('Additional MH per finding',2.0,15.0,7.0,0.5)
        avoidable_share=st.slider('Share of those MH realistically recoverable through better planning (%)',0,30,8)
        hourly_cost=st.slider('Fully loaded labor cost (USD/MH)',10,100,35,5)
        implementation_cost=st.number_input('Estimated cost of prediction / intervention per check (USD)',min_value=0,max_value=100000,value=500,step=100)
        additional_mh=prediction*mh_per_finding
        recovered_mh=additional_mh*avoidable_share/100
        capacity_value=recovered_mh*hourly_cost
        net=capacity_value-implementation_cost
        x,y,z=st.columns(3)
        x.metric('Expected additional MH',f'{additional_mh:,.0f}')
        y.metric('Potential MH recovered',f'{recovered_mh:,.1f}')
        z.metric('Net capacity value (USD)',f'${net:,.0f}')
        st.caption('Valor de capacidad recuperada, NO ahorro contable comprobado. No se monetizan demoras por separado para evitar doble conteo. La recuperación es un supuesto, no una predicción del Random Forest.')
        st.subheader('Prediction range')
        st.bar_chart(pd.DataFrame({'Estimated findings':[low,prediction,high]},index=['Lower','Expected','Upper']),horizontal=True,color='#67b7ea')
        st.divider()
        st.markdown('<div id="maida-ata"></div>', unsafe_allow_html=True)
        st.subheader('ATA Predictive Analysis')
        st.caption('Segundo Random Forest entrenado para seis capítulos ATA. La distribución se ajusta al total estimado por el modelo principal; no es una medición de fallas reales.')
        raw_ata=np.maximum(0,ata_model.predict(row[features])[0])
        scaled=raw_ata*prediction/raw_ata.sum() if raw_ata.sum()>0 else np.zeros_like(raw_ata)
        ata_view=pd.DataFrame({
            'ATA':[f'ATA {k} — {v}' for k,v in ATA_NAMES.items()],
            'Expected findings':np.round(scaled,1),
            'Estimated additional MH':np.round(scaled*mh_per_finding,1)
        }).sort_values('Expected findings',ascending=False)
        st.bar_chart(ata_view.set_index('ATA')[['Expected findings']],horizontal=True,color='#67b7ea')
        st.dataframe(ata_view,hide_index=True,use_container_width=True)
        st.subheader('Planning workload by ATA')
        st.caption('La estimación de MH usa el mismo supuesto ajustable por hallazgo para todos los capítulos. No representa un modelo de duración por ATA.')
        capacity=st.number_input('Contingency capacity available per ATA (MH)',min_value=0.0,max_value=2000.0,value=125.0,step=25.0)
        ata_view['Potential capacity gap (MH)']=np.maximum(0,ata_view['Estimated additional MH']-capacity).round(1)
        st.dataframe(ata_view[['ATA','Estimated additional MH','Potential capacity gap (MH)']],hide_index=True,use_container_width=True)

        with aircraft_explorer_panel.container():
            # MAIDA_AIRCRAFT_EXPLORER
            st.subheader('Aircraft workload explorer')
            st.caption('Select an ATA to highlight its indicative area and inspect the current forecast. The silhouette is schematic for the A320 family, not a maintenance drawing.')
            explorer_labels = list(ATA_NAMES)
            explorer_ata = st.radio(
                'System to explore', explorer_labels,
                format_func=lambda code: 'ATA ' + code + ' - ' + ATA_NAMES[code],
                horizontal=True, key='maida_aircraft_ata',
            )
            explorer_row = ata_view.loc[
                ata_view['ATA'].str.startswith('ATA ' + explorer_ata + ' ')
            ].iloc[0]
            explorer_total = float(ata_view['Expected findings'].sum())
            explorer_share = (
                100.0 * float(explorer_row['Expected findings']) / explorer_total
                if explorer_total > 0 else 0.0
            )
            explorer_notes = {
                '21': 'Air conditioning equipment and distribution extend across several areas. The central area is indicative only.',
                '25': 'Equipment and furnishings are represented by the cabin area; their actual locations depend on aircraft configuration.',
                '27': 'Flight controls include wing and tail surfaces plus distributed control equipment. This is not a finding location.',
                '29': 'Hydraulic equipment and lines extend across the aircraft. The highlighted areas are indicative only.',
                '32': 'Landing gear includes nose and main gear. Markers indicate general areas, not exact installation positions.',
                '53': 'Fuselage structure is represented by the body outline. Findings are not localized by this model.',
            }
            explorer_shapes = {
                '21': '<rect x="274" y="176" width="52" height="174" rx="20"/>',
                '25': '<rect x="283" y="108" width="34" height="268" rx="16"/>',
                '27': '<path d="M274 270 L96 324 L100 338 L277 296 Z M326 270 L504 324 L500 338 L323 296 Z M280 425 L223 466 L230 477 L288 450 Z M320 425 L377 466 L370 477 L312 450 Z"/>',
                '29': '<path d="M292 190 L308 190 L308 261 L431 306 L424 319 L308 282 L308 399 L292 399 L292 282 L176 319 L169 306 L292 261 Z"/>',
                '32': '<circle cx="300" cy="140" r="15"/><circle cx="267" cy="308" r="18"/><circle cx="333" cy="308" r="18"/>',
                '53': '<path d="M300 42 C271 61 272 104 272 149 L276 359 Q281 422 293 466 Q300 481 307 466 Q319 422 324 359 L328 149 C328 104 329 61 300 42 Z"/>',
            }
            explorer_svg = f"""
            <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 520" role="img"
             aria-labelledby="maida-aircraft-title maida-aircraft-desc" style="width:100%;max-height:420px">
             <title id="maida-aircraft-title">ATA {explorer_ata}: {ATA_NAMES[explorer_ata]}</title>
             <desc id="maida-aircraft-desc">Top view schematic. Highlighted areas are indicative system associations, not predicted fault locations.</desc>
             <g fill="#24364c" stroke="#b6c5d8" stroke-width="2" stroke-linejoin="round">
             <path d="M278 224 L99 311 L89 338 L278 287 Z M322 224 L501 311 L511 338 L322 287 Z"/>
             <path d="M284 412 L223 458 L220 478 L293 450 Z M316 412 L377 458 L380 478 L307 450 Z"/>
             <path d="M300 42 C271 61 272 104 272 149 L276 359 Q281 422 293 466 Q300 481 307 466 Q319 422 324 359 L328 149 C328 104 329 61 300 42 Z"/>
             </g>
             <g fill="#67b7ea" fill-opacity="0.45" stroke="#a2d7f7" stroke-width="3">{explorer_shapes[explorer_ata]}</g>
             <g fill="#f1f5fa" font-family="sans-serif" font-size="15">
             <text x="300" y="22" text-anchor="middle">NOSE</text>
             <text x="300" y="510" text-anchor="middle">TOP VIEW - INDICATIVE SYSTEM AREA</text>
             </g>
            </svg>
            """
            explorer_visual, explorer_details = st.columns([1.1, 1])
            with explorer_visual:
                import streamlit.components.v1 as aircraft_components
                aircraft_components.html(explorer_svg.strip(), height=440, scrolling=False)
                st.caption('Blue highlight = selected system area. Color does not indicate risk or an observed fault.')
            with explorer_details:
                st.markdown('**' + str(explorer_row['ATA']) + '**')
                st.caption('Aircraft: ' + str(st.session_state['maida_inputs']['aircraft_model']))
                explorer_m1, explorer_m2 = st.columns(2)
                explorer_m1.metric('Selected ATA findings', f"{float(explorer_row['Expected findings']):,.1f}")
                explorer_m2.metric('Selected ATA additional MH', f"{float(explorer_row['Estimated additional MH']):,.1f}")
                explorer_m3, explorer_m4 = st.columns(2)
                explorer_m3.metric('Selected ATA demand share', f'{explorer_share:.1f}%')
                explorer_m4.metric('Selected ATA capacity gap (MH)', f"{float(explorer_row['Potential capacity gap (MH)']):,.1f}")
                st.info(explorer_notes[explorer_ata])
                st.caption('Gap uses the available-per-ATA contingency assumption above. It differs from the shared personnel allocation later in the page.')
            st.dataframe(
                ata_view.loc[ata_view['ATA'] == explorer_row['ATA']],
                hide_index=True, use_container_width=True,
            )
            st.caption('Synthetic forecast. System associations do not locate defects, establish airworthiness, or authorize maintenance.')

        top=ata_view.iloc[0]
        st.info(f"Planning priority: {top['ATA']} — estimated {top['Expected findings']:.1f} findings. Verify staffing, tooling and material readiness with authorized planners.")
        st.caption('Estas recomendaciones son indicativas y no autorizan mantenimiento, inspecciones ni reparaciones.')
        st.divider()
        st.markdown('<div id="maida-resources"></div>', unsafe_allow_html=True)
        st.subheader('Material & Manpower Readiness — scenario planner')
        st.caption('Planeación exploratoria. Capacidad, personal, materiales y costos son entradas del usuario; NO los predice la IA.')
        with st.expander('Scenario assumptions', expanded=True):
            a1,a2,a3=st.columns(3)
            with a1:
                hours_per_technician=st.number_input('Productive MH per technician in planning window', min_value=1.0,max_value=200.0,value=32.0,step=4.0)
                reserve_cost=st.number_input('Cost per reserved technician (USD)',min_value=0.0,max_value=100000.0,value=400.0,step=50.0)
            with a2:
                available_techs=st.number_input('Available contingency technicians (shared across ATA)',min_value=0,max_value=1000,value=8,step=1)
                expedite_cost=st.number_input('Material expediting cost per priority ATA (USD)',min_value=0.0,max_value=100000.0,value=250.0,step=50.0)
            with a3:
                readiness_budget=st.number_input('Readiness budget (USD)',min_value=0.0,max_value=10000000.0,value=5000.0,step=250.0)
                material_lead_days=st.number_input('Assumed material lead time (days)',min_value=0,max_value=365,value=5,step=1)
        # Allocate one shared pool of productive hours, not separately rounded technicians per ATA.
        demand=ata_view[['ATA','Expected findings','Estimated additional MH']].copy().reset_index(drop=True)
        demand['Demand MH']=demand['Estimated additional MH'].astype(float)
        total_demand=float(demand['Demand MH'].sum())
        available_capacity=float(available_techs)*hours_per_technician
        remaining_capacity=available_capacity
        allocations=[]
        for mh in demand['Demand MH']:
            allocated=min(float(mh),remaining_capacity)
            allocations.append(allocated)
            remaining_capacity-=allocated
        demand['Allocated MH']=np.round(allocations,1)
        demand['Uncovered MH']=np.maximum(0,demand['Demand MH']-np.array(allocations)).round(1)
        demand['Priority']=np.where(demand['Uncovered MH']>0.05,'Needs review','Covered')
        uncovered_exact=max(0,total_demand-available_capacity)
        total_uncovered=round(uncovered_exact,1)
        # Staffing is calculated globally to avoid double-counting technician headcount.
        required_extra=int(np.ceil(max(0,uncovered_exact-1e-9)/hours_per_technician))
        priority_count=int((demand['Uncovered MH']>0.05).sum())
        staffing_budget=required_extra*reserve_cost
        materials_budget=priority_count*expedite_cost
        total_budget=staffing_budget+materials_budget
        st.subheader('Executive decision dashboard')
        st.caption('Resumen de demanda y capacidad para el escenario; no es un plan operativo aprobado.')
        e1,e2,e3,e4=st.columns(4)
        e1.metric('Total demand (MH)',f'{total_demand:,.1f}')
        e2.metric('Available capacity (MH)',f'{available_capacity:,.1f}')
        e3.metric('Uncovered (MH)',f'{total_uncovered:,.1f}')
        e4.metric('Budget variance (USD)',f'${readiness_budget-total_budget:,.0f}')
        st.progress(min(1.0,available_capacity/total_demand) if total_demand>0 else 1.0,text=f'Capacity coverage: {min(100,100*available_capacity/total_demand) if total_demand>0 else 100:.1f}%')
        k1,k2,k3,k4=st.columns(4)
        k1.metric('Extra technicians (global)',f'{required_extra:,}')
        k2.metric('ATA with capacity gaps',f'{priority_count:,}')
        k3.metric('Readiness cost (USD)',f'${total_budget:,.0f}')
        k4.metric('Budget (USD)',f'${readiness_budget:,.0f}')
        st.subheader('Shared resource allocation by ATA')
        st.dataframe(demand[['ATA','Expected findings','Demand MH','Allocated MH','Uncovered MH','Priority']],hide_index=True,use_container_width=True)
        if total_budget>readiness_budget:
            st.warning(f'Full-readiness scenario exceeds budget by ${total_budget-readiness_budget:,.0f}.')
        else:
            st.success(f'Full-readiness scenario is within budget, with ${readiness_budget-total_budget:,.0f} remaining.')
        st.subheader('Budget decision scenarios')
        st.caption('Alternativas hipotéticas. Se priorizan ATA por MH esperadas; no se optimizan turnos, competencias, ni stock.')
        def scenario(extra_techs):
            capacity=(available_techs+extra_techs)*hours_per_technician
            remaining=capacity
            gaps=[]
            for mh in demand['Demand MH']:
                used=min(float(mh),remaining)
                remaining-=used
                gaps.append(max(0,float(mh)-used))
            priority=sum(g>0.05 for g in gaps)
            return {'Additional technicians':extra_techs,'Capacity coverage (%)':round(100*min(capacity,total_demand)/total_demand,1) if total_demand else 100.0,'Uncovered MH':round(sum(gaps),1),'ATA needing review':priority,'Estimated cost (USD)':extra_techs*reserve_cost+priority*expedite_cost}
        full=scenario(required_extra)
        affordable=[scenario(n) for n in range(required_extra+1) if scenario(n)['Estimated cost (USD)']<=readiness_budget]
        best=min(affordable,key=lambda x:(x['Uncovered MH'],x['Estimated cost (USD)'])) if affordable else None
        scenarios=[dict(Scenario='Current capacity',**scenario(0))]
        if best is not None: scenarios.append(dict(Scenario='Best within budget (heuristic)',**best))
        scenarios.append(dict(Scenario='Full staffing coverage',**full))
        scenario_table=pd.DataFrame(scenarios).drop_duplicates(subset=['Additional technicians','Estimated cost (USD)'])
        st.dataframe(scenario_table,hide_index=True,use_container_width=True)
        if best is None:
            st.warning('No evaluated staffing scenario fits the entered budget because material expediting assumptions alone exceed it. Review assumptions.')
        elif best['Uncovered MH']>0.05:
            st.info(f"Within-budget option: add {best['Additional technicians']} technicians; approximately {best['Uncovered MH']:,.1f} MH remain uncovered. This is not an optimized work schedule.")
        else:
            st.info(f"Within-budget option: add {best['Additional technicians']} technicians; modeled MH are covered. Verify qualifications, material stock and shift availability.")
        st.caption(f'Material lead time assumption: {material_lead_days} days. Material priority is inferred from uncovered MH, not from a parts-demand model. Budget figures are hypothetical.')
        st.caption('Allocation: a shared pool of MH is assigned in descending ATA demand. Additional technician count is rounded once on the TOTAL shortfall; this avoids double-counting headcount across ATA. Individual technicians are not scheduled.')
        st.divider()
        st.markdown('<div id="maida-tat"></div>', unsafe_allow_html=True)
        st.subheader('TAT Risk & Operational Impact — scenario analysis')
        st.caption('Modelo determinista de capacidad, NO predicción de TAT ni probabilidad de retraso. Solo considera las MH adicionales de non-routines; excluye trabajo planificado, secuencias, inspecciones, materiales, certificación y restricciones de hangar.')
        with st.expander('TAT scenario assumptions', expanded=True):
            t1,t2,t3=st.columns(3)
            with t1:
                tat_window=st.number_input('Days allocated for non-routine contingency',min_value=1,max_value=120,value=5,step=1)
                daily_mh=st.number_input('Productive MH per technician per day',min_value=1.0,max_value=24.0,value=8.0,step=0.5)
            with t2:
                tat_techs=st.number_input('Technicians assigned to non-routines per day',min_value=0,max_value=1000,value=8,step=1)
                tat_buffer=st.number_input('Existing contingency buffer (MH)',min_value=0.0,max_value=100000.0,value=0.0,step=25.0)
            with t3:
                tat_daily_cost=st.number_input('Hypothetical exposure per extra day (USD)',min_value=0.0,max_value=10000000.0,value=10000.0,step=1000.0)
                tat_extra_techs=st.number_input('Additional technicians for mitigation scenario',min_value=0,max_value=1000,value=4,step=1)
        st.caption('Supuesto: la capacidad diaria se dedica a las MH adicionales de non-routines y permanece constante durante la ventana. El buffer de MH se descuenta una sola vez de la demanda. No se suma el costo de retraso al valor de capacidad recuperada.')
        effective_demand=max(0.0,total_demand-tat_buffer)
        def tat_scenario(label, techs):
            per_day=float(techs)*daily_mh
            window_capacity=per_day*tat_window
            outstanding=max(0.0,effective_demand-window_capacity)
            if outstanding<1e-8:
                days=0
                status='Covered in assumed window'
                exposure=0.0
            elif per_day<=0:
                days=None
                status='No daily capacity: duration undefined'
                exposure=None
            else:
                days=int(np.ceil(outstanding/per_day-1e-10))
                status='Beyond assumed window'
                exposure=days*tat_daily_cost
            return {'Scenario':label,'Daily technicians':int(techs),'Daily capacity (MH)':round(per_day,1),'Window capacity (MH)':round(window_capacity,1),'Residual MH':round(outstanding,1),'Illustrative extra days':days,'Hypothetical delay exposure (USD)':exposure,'Status':status}
        base_tat=tat_scenario('Current staffing',tat_techs)
        mitigated_tat=tat_scenario('Additional staffing',tat_techs+tat_extra_techs)
        tat_table=pd.DataFrame([base_tat,mitigated_tat])
        tt1,tt2,tt3=st.columns(3)
        tt1.metric('Non-routine contingency demand (MH)',f'{effective_demand:,.1f}')
        tt2.metric('Daily contingency capacity (MH)',f'{base_tat["Daily capacity (MH)"]:,.1f}')
        tt3.metric('Illustrative days beyond window',str(base_tat['Illustrative extra days']) if base_tat['Illustrative extra days'] is not None else 'N/A')
        st.dataframe(tat_table,hide_index=True,use_container_width=True)
        if base_tat['Illustrative extra days'] is None:
            st.warning('No hay capacidad diaria asignada. No es posible estimar días adicionales; el resultado no debe interpretarse como cero retraso.')
        elif base_tat['Illustrative extra days']>0:
            st.warning(f"Con estos supuestos, las MH adicionales exceden la ventana por aproximadamente {base_tat['Illustrative extra days']} días de capacidad. Esto NO equivale a días de retraso real del C-Check.")
        else:
            st.success('La carga adicional simulada cabe dentro de la ventana de contingencia definida. Esto NO garantiza cumplir el TAT real.')
        st.caption('Exposición económica = días adicionales ilustrativos × costo hipotético por día. Es sensibilidad financiera, NO pérdida observada, ahorro alcanzable ni costo contractual confirmado.')
        st.divider()
        st.markdown('<div id="maida-options"></div>', unsafe_allow_html=True)
        st.subheader('Decision Optimization Engine — staffing alternatives')
        st.caption('Comparador exhaustivo de escenarios enteros de técnicos adicionales. No optimiza programación de tareas, turnos, habilidades, ruta crítica ni compras reales.')
        with st.expander('Optimization controls', expanded=True):
            opt_a,opt_b=st.columns(2)
            with opt_a:
                max_opt_techs=st.number_input('Maximum additional technicians to evaluate',min_value=0,max_value=100,value=25,step=1,key='opt_max')
            with opt_b:
                opt_budget=st.number_input('Optimization budget (USD)',min_value=0.0,max_value=10000000.0,value=float(readiness_budget),step=250.0,key='opt_budget')
        st.caption('Para mantener consistencia: cada técnico extra añade horas al pool de planificación (MH por ventana) y a la capacidad diaria del escenario TAT. El costo por técnico es el supuesto de reserva, no una tarifa diaria. El material se estima por ATA aún sin cubrir.')
        options=[]
        for n in range(int(max_opt_techs)+1):
            pool_mh=(available_techs+n)*hours_per_technician
            remaining_pool=pool_mh
            unresolved_ata=0
            for mh in demand['Demand MH']:
                assigned=min(float(mh),remaining_pool)
                remaining_pool-=assigned
                if float(mh)-assigned>0.05:
                    unresolved_ata+=1
            uncovered=max(0.0,total_demand-pool_mh)
            staffing_cost=n*reserve_cost
            material_cost=unresolved_ata*expedite_cost
            readiness_cost=staffing_cost+material_cost
            # The TAT model and readiness model have distinct baselines and time horizons.
            tat_result=tat_scenario('Option',tat_techs+n)
            extra_days=tat_result['Illustrative extra days']
            exposure=tat_result['Hypothetical delay exposure (USD)']
            options.append({
                'Extra technicians':n,
                'Readiness cost (USD)':round(readiness_cost,2),
                'Staffing cost (USD)':round(staffing_cost,2),
                'Material allowance (USD)':round(material_cost,2),
                'Uncovered planning MH':round(uncovered,1),
                'ATA needing review':unresolved_ata,
                'Illustrative extra days':extra_days,
                'Hypothetical delay exposure (USD)':exposure,
                'Within budget':readiness_cost<=opt_budget+1e-8,
                'Scenario cost + exposure (USD)':round(readiness_cost+exposure,2) if exposure is not None else None,
            })
        optimization=pd.DataFrame(options)
        feasible=optimization[optimization['Within budget'] & optimization['Illustrative extra days'].notna()].copy()
        if feasible.empty:
            st.warning('No hay una alternativa evaluada dentro del presupuesto con capacidad diaria de TAT definida. Aumenta el presupuesto, el rango o revisa los supuestos.')
        else:
            # Primary goal: shortest illustrative extra duration; secondary: smallest readiness cost.
            recommended=feasible.sort_values(['Illustrative extra days','Readiness cost (USD)','Extra technicians']).iloc[0]
            opt1,opt2,opt3=st.columns(3)
            opt1.metric('Recommended extra technicians',str(int(recommended['Extra technicians'])))
            opt2.metric('Illustrative extra days',str(int(recommended['Illustrative extra days'])))
            opt3.metric('Readiness cost (USD)',f"${recommended['Readiness cost (USD)']:,.0f}")
            st.info(f"Best feasible scenario for minimum illustrative extra days: {int(recommended['Extra technicians'])} additional technicians, ${recommended['Readiness cost (USD)']:,.0f} assumed readiness cost, {recommended['Uncovered planning MH']:,.1f} uncovered planning MH. This is not an approved staffing recommendation.")
            st.caption('Selection objective: minimize illustrative extra days subject to budget, then minimize readiness cost. An equal-duration, lower-cost option wins. It is NOT a global economic optimum.')
            st.markdown('**Feasible options: exposure sensitivity**')
            st.line_chart(feasible.set_index('Extra technicians')[['Readiness cost (USD)','Hypothetical delay exposure (USD)']])
            economic=feasible.sort_values(['Scenario cost + exposure (USD)','Readiness cost (USD)']).iloc[0]
            st.caption(f"Sensitivity-only minimum of readiness cost + hypothetical delay exposure: {int(economic['Extra technicians'])} extra technicians. This combines assumptions for comparison, not realized costs or savings; it excludes other operating costs.")
        st.dataframe(optimization,hide_index=True,use_container_width=True)
        st.download_button('EXPORT OPTIMIZATION OPTIONS CSV',optimization.to_csv(index=False).encode('utf-8'),'maida_optimization_options.csv','text/csv',key='export_opt')
        st.caption('WARNING: The planning capacity baseline and TAT daily staffing baseline are separately configurable. Align their values and planning horizons before interpreting alternatives. Materials are a cost allowance, not a predicted bill of materials.')
        st.divider()
        st.markdown('<div id="maida-risk"></div>', unsafe_allow_html=True)
        st.subheader('Risk-Aware Decision Intelligence — demand uncertainty')
        st.caption('Análisis de sensibilidad determinista: los multiplicadores de demanda NO son intervalos de confianza ni probabilidades aprendidas por la IA. La recomendación robusta minimiza el peor número de jornadas adicionales bajo el presupuesto, con costo como desempate.')
        with st.expander('Uncertainty & horizon controls', expanded=True):
            u1,u2,u3=st.columns(3)
            with u1:
                demand_low=st.number_input('Low demand multiplier',min_value=0.1,max_value=1.0,value=0.85,step=0.05,key='risk_low')
                synchronize=st.checkbox('Align planning horizon to TAT window',value=True,key='risk_sync')
            with u2:
                demand_high=st.number_input('High demand multiplier',min_value=1.0,max_value=3.0,value=1.20,step=0.05,key='risk_high')
                effective_tech_mh=tat_window*daily_mh if synchronize else hours_per_technician
            with u3:
                risk_budget=st.number_input('Risk scenario budget (USD)',min_value=0.0,max_value=10000000.0,value=float(opt_budget),step=250.0,key='risk_budget')
                st.metric('Planning MH per technician (risk scenarios)',f'{effective_tech_mh:,.1f}')
        if synchronize:
            st.info(f'Planning horizon aligned: {tat_window} days × {daily_mh:g} MH/day = {effective_tech_mh:g} MH per technician. The risk analysis uses the TAT baseline of {tat_techs} technicians for both planning and duration. Earlier v1.7 sections retain their independently configured assumptions.')
        else:
            st.warning('Planning and TAT horizons remain distinct. Compare planning shortfalls and duration only after checking both time windows.')
        # A single, explicit baseline is used in the risk module for both duration and MH coverage.
        risk_rows=[]
        risk_scenarios=[('Low',float(demand_low)),('Central',1.0),('High',float(demand_high))]
        for n in range(int(max_opt_techs)+1):
            for label,mult in risk_scenarios:
                scenario_demand=float(total_demand)*mult
                scenario_ata=[float(x)*mult for x in demand['Demand MH']]
                total_capacity=(tat_techs+n)*effective_tech_mh
                planning_gap=max(0.0,scenario_demand-total_capacity)
                remaining_capacity=total_capacity
                ata_to_review=0
                for mh in scenario_ata:
                    covered=min(mh,remaining_capacity)
                    remaining_capacity-=covered
                    if mh-covered>0.05: ata_to_review+=1
                readiness=n*reserve_cost+ata_to_review*expedite_cost
                daily_capacity=(tat_techs+n)*daily_mh
                tat_demand=max(0.0,scenario_demand-tat_buffer)
                excess=max(0.0,tat_demand-daily_capacity*tat_window)
                days=(int(np.ceil(excess/daily_capacity-1e-10)) if daily_capacity>0 else (0 if excess<=1e-8 else None))
                exposure=(days*tat_daily_cost if days is not None else None)
                risk_rows.append({'Extra technicians':n,'Demand scenario':label,'Demand multiplier':mult,'Demand MH':round(scenario_demand,1),'Planning capacity MH':round(total_capacity,1),'Uncovered MH':round(planning_gap,1),'ATA needing review':ata_to_review,'Illustrative extra days':days,'Readiness cost (USD)':round(readiness,2),'Hypothetical exposure (USD)':exposure,'Within budget':readiness<=risk_budget+1e-8})
        risk_df=pd.DataFrame(risk_rows)
        # Robust budget compliance is checked across all scenarios; an undefined duration is never interpreted as zero.
        robust=[]
        for n,g in risk_df.groupby('Extra technicians',sort=True):
            valid=g['Illustrative extra days'].notna().all()
            within=g['Within budget'].all()
            worst_days=int(g['Illustrative extra days'].max()) if valid else None
            robust.append({'Extra technicians':int(n),'Budget feasible in all scenarios':bool(within),'Worst-case extra days':worst_days,'Worst-case readiness cost (USD)':float(g['Readiness cost (USD)'].max()),'Worst-case uncovered MH':float(g['Uncovered MH'].max()),'Mean illustrative extra days':float(g['Illustrative extra days'].mean()) if valid else None})
        robust_df=pd.DataFrame(robust)
        robust_ok=robust_df[robust_df['Budget feasible in all scenarios'] & robust_df['Worst-case extra days'].notna()]
        if robust_ok.empty:
            st.warning('No feasible robust alternative in the evaluated range. Try a larger budget or review the scenario assumptions.')
        else:
            best_r=robust_ok.sort_values(['Worst-case extra days','Worst-case readiness cost (USD)','Extra technicians']).iloc[0]
            r1,r2,r3=st.columns(3)
            r1.metric('Robust additional technicians',str(int(best_r['Extra technicians'])))
            r2.metric('Worst-case extra days',str(int(best_r['Worst-case extra days'])))
            r3.metric('Worst-case readiness cost',f"${best_r['Worst-case readiness cost (USD)']:,.0f}")
            st.info(f"Robust sensitivity choice: {int(best_r['Extra technicians'])} additional technicians, {int(best_r['Worst-case extra days'])} worst-case illustrative extra days across the three demand assumptions. Maximum uncovered planning MH: {best_r['Worst-case uncovered MH']:,.1f}. Not an operational staffing authorization.")
            selected=risk_df[risk_df['Extra technicians']==int(best_r['Extra technicians'])]
            st.dataframe(selected,hide_index=True,use_container_width=True)
        st.markdown('**Scenario sensitivity — illustrative extra days**')
        plot_df=risk_df.pivot(index='Extra technicians',columns='Demand scenario',values='Illustrative extra days')
        st.line_chart(plot_df)
        st.caption('Risk module assumptions: no material availability prediction, skill matrix, shift scheduling, task precedence or aircraft critical path. Material cost is an allowance per ATA with uncovered MH, not a purchase forecast. The low/high multipliers are user-selected stress tests.')
        st.download_button('EXPORT RISK SCENARIOS CSV',risk_df.to_csv(index=False).encode('utf-8'),'maida_v1_8_risk_scenarios.csv','text/csv',key='export_risk')
        st.download_button('EXPORT ROBUST COMPARISON CSV',robust_df.to_csv(index=False).encode('utf-8'),'maida_v1_8_robust_comparison.csv','text/csv',key='export_robust')
        st.download_button('EXPORT TAT SCENARIOS CSV',tat_table.to_csv(index=False).encode('utf-8'),'maida_tat_scenarios.csv','text/csv',key='export_tat')
        demand.insert(0,'aircraft_model',st.session_state['maida_inputs']['aircraft_model'])
        demand['assumed_productive_mh_per_technician']=hours_per_technician
        demand['assumed_material_lead_days']=material_lead_days
        st.download_button('EXPORT RESOURCE ALLOCATION CSV',demand.to_csv(index=False).encode('utf-8'),'maida_resource_allocation.csv','text/csv',key='export_readiness')
        st.download_button('EXPORT EXECUTIVE SCENARIOS CSV',scenario_table.to_csv(index=False).encode('utf-8'),'maida_executive_scenarios.csv','text/csv',key='export_exec')

        export_ata=ata_view.copy()
        export_ata.insert(0,'aircraft_model',st.session_state['maida_inputs']['aircraft_model'])
        st.download_button('EXPORT ATA FORECAST CSV',export_ata.to_csv(index=False).encode('utf-8'),'maida_ata_forecast.csv','text/csv')
        st.subheader('Planning suggestions')
        st.write('• Revisar disponibilidad de repuestos de alta rotación antes de inducción.')
        st.write('• Reservar capacidad de contingencia para discrepancias no rutinarias.')
        st.write('• Validar cualquier acción con Planning, Engineering y procedimientos aprobados.')
        export=row.copy();export['predicted_non_routines']=round(prediction,1);export['indicative_low']=round(low,1);export['indicative_high']=round(high,1);export['assumed_mh_per_finding']=mh_per_finding;export['assumed_recoverable_percent']=avoidable_share;export['potential_recovered_mh']=round(recovered_mh,1);export['net_capacity_value_usd']=round(net,2)
        st.download_button('EXPORT SCENARIO CSV',export.to_csv(index=False).encode('utf-8'),'maida_prediction.csv','text/csv')



        # MAIDA_SCENARIO_COMPARISON
        current_scenario = {
            "Expected findings": float(prediction),
            "Additional demand (MH)": float(total_demand),
            "Planning capacity (MH)": float(available_capacity),
            "Planning coverage (%)": (
                min(100.0, 100.0 * available_capacity / total_demand)
                if total_demand > 0 else 100.0
            ),
            "Uncovered planning MH": float(total_uncovered),
            "Readiness budget (USD)": float(readiness_budget),
            "Full-readiness cost (USD)": float(total_budget),
            "Illustrative extra days": base_tat["Illustrative extra days"],
        }
        scenario_context = {
            "aircraft": dict(st.session_state["maida_inputs"]),
            "planning": {
                "technicians": available_techs,
                "hours_per_technician": hours_per_technician,
                "reserve_cost": reserve_cost,
                "expedite_cost": expedite_cost,
            },
            "tat": {
                "technicians": tat_techs,
                "daily_mh": daily_mh,
                "window_days": tat_window,
                "buffer_mh": tat_buffer,
            },
        }

        with scenario_comparison.container():
            st.subheader("Scenario comparison")
            st.caption(
                "Save a baseline, then adjust the assumptions below. "
                "Changes are current minus baseline; positive is not "
                "automatically better. Coverage changes are percentage points."
            )
            save_col, clear_col = st.columns(2)
            save_baseline = save_col.button(
                "SAVE CURRENT AS BASELINE",
                key="save_comparison_baseline",
                use_container_width=True,
            )
            clear_baseline = clear_col.button(
                "CLEAR BASELINE",
                key="clear_comparison_baseline",
                use_container_width=True,
            )

            if clear_baseline:
                st.session_state.pop("maida_comparison_baseline", None)
            if save_baseline:
                st.session_state["maida_comparison_baseline"] = {
                    "metrics": current_scenario.copy(),
                    "context": scenario_context,
                }

            saved = st.session_state.get("maida_comparison_baseline")
            if saved is None:
                st.info("Save the current scenario to start comparing.")
            else:
                if saved["context"]["aircraft"] != scenario_context["aircraft"]:
                    st.warning(
                        "Aircraft inputs differ from the saved baseline. "
                        "The comparison includes those changes."
                    )

                rows = []
                for name, current in current_scenario.items():
                    baseline = saved["metrics"][name]
                    change = (
                        current - baseline
                        if current is not None and baseline is not None
                        else None
                    )
                    rows.append({
                        "Metric": name,
                        "Baseline": baseline,
                        "Current": current,
                        "Change": change,
                    })

                comparison_table = pd.DataFrame(rows)
                st.dataframe(
                    comparison_table,
                    hide_index=True,
                    use_container_width=True,
                )
                st.caption(
                    "Undefined duration remains N/A, never zero. "
                    "The baseline lasts only for this browser session. "
                    "Synthetic scenarios, not verified operational outcomes."
                )
                with st.expander("Saved baseline inputs"):
                    st.json(saved["context"])

                st.download_button(
                    "EXPORT COMPARISON CSV",
                    comparison_table.to_csv(index=False).encode("utf-8"),
                    "maida_scenario_comparison.csv",
                    "text/csv",
                    key="export_scenario_comparison",
                )


        # MAIDA_SCENARIO_REPORT
        from html import escape as report_escape
        from datetime import datetime as report_datetime, timezone as report_timezone

        report_timestamp = report_datetime.now(report_timezone.utc)
        report_aircraft = str(
            st.session_state["maida_inputs"]["aircraft_model"]
        )

        def report_table(values):
            return pd.DataFrame(
                [(str(k).replace("_", " ").capitalize() if "_" in str(k) else k, v) for k, v in values.items()], columns=["Input or metric", "Value"]
            ).to_html(index=False, escape=True, border=0)

        report_prediction = {
            "Expected non-routines": round(prediction, 1),
            "Indicative lower bound": round(low, 1),
            "Indicative upper bound": round(high, 1),
            "Additional MH per finding": mh_per_finding,
            "Additional demand MH": round(total_demand, 1),
        }
        report_planning = {
            "Available technicians": available_techs,
            "Productive MH per technician in planning window": hours_per_technician,
            "Shared available capacity MH": available_capacity,
            "Uncovered planning MH": total_uncovered,
            "Independent contingency capacity per ATA MH": capacity,
            "Readiness budget USD": readiness_budget,
            "Cost per reserved technician USD": reserve_cost,
            "Material expediting allowance per priority ATA USD": expedite_cost,
            "Material lead time assumption days": material_lead_days,
            "Full-readiness scenario cost USD": total_budget,
        }
        report_tat_inputs = {
            "Contingency window days": tat_window,
            "Daily technicians": tat_techs,
            "Productive MH per technician per day": daily_mh,
            "Existing buffer MH": tat_buffer,
            "Additional mitigation technicians": tat_extra_techs,
            "Hypothetical exposure per extra day USD": tat_daily_cost,
        }

        report_css = """
        body {font-family:Arial,sans-serif;color:#182435;max-width:1100px;
              margin:40px auto;padding:0 24px;line-height:1.5}
        h1,h2 {color:#183c58}
        table {border-collapse:collapse;width:100%;margin:16px 0 28px;
               font-size:13px}
        th,td {border:1px solid #b8c5d1;padding:8px;text-align:left}
        th {background:#edf3f8}
        .notice {background:#fff3d6;border-left:5px solid #9a6700;padding:16px}
        .table-wrap {overflow-x:auto}
        @media print {
            body {margin:0;max-width:none;padding:0}
            tr {break-inside:avoid}
            h2 {break-after:avoid}
            thead {display:table-header-group}
            .table-wrap {overflow:visible}
            @page {size:A4 landscape;margin:14mm}
        }
        """


        # MAIDA_REPORT_PRINT_LAYOUT
        report_column_labels = {
            "aircraft_model": "Aircraft model",
            "assumed_productive_mh_per_technician": "Productive MH per technician",
            "assumed_material_lead_days": "Material lead time (days)",
            "Estimated additional MH": "Additional demand (MH)",
            "Potential capacity gap (MH)": "Per-ATA capacity gap (MH)",
            "Hypothetical delay exposure (USD)": "Illustrative exposure (USD)",
        }

        report_css += """
        table {table-layout:auto}
        th,td {overflow-wrap:anywhere;vertical-align:top}
        @media print {
            @page {size:A4 landscape;margin:12mm}
            body {font-size:11px;line-height:1.35}
            table {font-size:10px;break-inside:avoid}
            th,td {padding:5px}
            h1 {font-size:23px}
            h2 {font-size:16px;break-after:avoid}
            p {orphans:3;widows:3}
            thead {display:table-header-group}
            tr {break-inside:avoid}
        }
        """
        report_html = (
            '<!doctype html><html lang="en"><head>'
            '<meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<title>MAIDA scenario report</title><style>'
            + report_css
            + '</style></head><body>'
            '<h1>MAIDA - Maintenance planning scenario</h1>'
            '<p>Aircraft: <strong>'
            + report_escape(report_aircraft)
            + '</strong><br>Generated: '
            + report_timestamp.strftime("%Y-%m-%d %H:%M:%S UTC")
            + '</p>'
            '<p class="notice"><strong>SYNTHETIC RESEARCH PROTOTYPE.</strong> '
            'Not for operational or airworthiness decisions. Findings are '
            'model estimates. Staffing, effort and costs are assumptions. '
            'Capacity days are not predicted actual maintenance delays.</p>'
            '<h2>1. Aircraft inputs</h2>'
            + report_table(st.session_state["maida_inputs"])
            + '<h2>2. Prediction and demand</h2>'
            + report_table(report_prediction)
            + '<p>The bounds use residual percentiles from synthetic test '
            'checks. They are not calibrated confidence intervals.</p>'
            '<h2>3. ATA forecast</h2><div class="table-wrap">'
            + ata_view.rename(columns=report_column_labels).to_html(index=False, escape=True, border=0)
            + '</div><p>ATA gaps use the independent per-ATA capacity input. '
            'They differ from shared staffing allocation below.</p>'
            '<h2>4. Planning assumptions and shared allocation</h2>'
            + report_table(report_planning)
            + '<div class="table-wrap">'
            + demand.rename(columns=report_column_labels).to_html(index=False, escape=True, border=0)
            + '</div><h2>5. Budget alternatives</h2><div class="table-wrap">'
            + scenario_table.rename(columns=report_column_labels).to_html(index=False, escape=True, border=0)
            + '</div><h2>6. TAT capacity scenarios</h2>'
            + report_table(report_tat_inputs)
            + '<div class="table-wrap">'
            + tat_table.rename(columns=report_column_labels).to_html(
                index=False, escape=True, border=0, na_rep="N/A"
            )
            + '</div><p>Planning and TAT have separately configured staffing '
            'and time horizons. Undefined duration is N/A, not zero. '
            'Material availability, task precedence, skills and aircraft '
            'critical path are not modeled.</p>'
            '<p>This report captures the inputs and tables of this run. '
            'It is not an approved maintenance plan.</p></body></html>'
        )

        with report_export_panel.container():
            st.download_button(
                "DOWNLOAD SCENARIO REPORT",
                data=report_html.encode("utf-8"),
                file_name=(
                    "maida_scenario_"
                    + report_timestamp.strftime("%Y%m%d_%H%M%S")
                    + ".html"
                ),
                mime="text/html",
                key="download_scenario_html",
                use_container_width=True,
            )
            st.caption(
                "Includes aircraft inputs, ATA forecast, resource assumptions "
                "and TAT scenarios. Open the downloaded file in a browser "
                "to print or save as PDF."
            )


        # MAIDA_PERSISTENT_HISTORY
        from maida_history import show_history
        import json as history_json
        history_snapshot = {
            'metrics': current_scenario.copy(),
            'context': scenario_context,
            'inputs': {
                'aircraft': dict(st.session_state['maida_inputs']),
                'prediction': report_prediction,
                'planning': report_planning,
                'tat': report_tat_inputs,
                'economic': {
                    'mh_per_finding': mh_per_finding,
                    'recoverable_percent': avoidable_share,
                    'hourly_cost_usd': hourly_cost,
                    'implementation_cost_usd': implementation_cost,
                },
                'optimization': {
                    'maximum_additional_technicians': max_opt_techs,
                    'budget_usd': opt_budget,
                },
                'uncertainty': {
                    'low_multiplier': demand_low, 'high_multiplier': demand_high,
                    'align_horizons': synchronize, 'budget_usd': risk_budget,
                },
            },
            'results': {
                name: history_json.loads(table.to_json(orient='records'))
                for name, table in {
                    'ata': ata_view, 'resource_allocation': demand,
                    'budget_scenarios': scenario_table, 'tat': tat_table,
                    'optimization': optimization, 'risk': risk_df,
                    'robust_comparison': robust_df,
                }.items()
            },
            'limitations': 'Synthetic research prototype. Capacity scenarios are not predicted operational delays.',
        }
        with history_panel.container():
            show_history(ROOT, history_snapshot)

        with control_tower.container():
            st.caption(
                'ACTIVE SCENARIO | '
                + st.session_state['maida_inputs']['aircraft_model']
                + ' | Synthetic data'
            )
            ct1, ct2, ct3, ct4 = st.columns(4)
            ct1.metric('Expected findings', f'{prediction:.0f}')
            ct2.metric('Additional demand (MH)', f'{total_demand:,.1f}')
            coverage = (
                min(100.0, 100.0 * available_capacity / total_demand)
                if total_demand > 0 else 100.0
            )
            ct3.metric('Planning capacity coverage', f'{coverage:.1f}%')
            extra_days = base_tat['Illustrative extra days']
            ct4.metric(
                'Illustrative days beyond window',
                str(extra_days) if extra_days is not None else 'N/A'
            )
            st.caption(
                'Coverage uses the planning pool. Days use the separately '
                'configured TAT assumptions. Synthetic scenario only; '
                'not a delay probability or an approved operating plan.'
            )
            if extra_days is None:
                st.warning('No daily capacity: duration cannot be estimated.')
            elif extra_days > 0:
                st.warning(
                    f'Simulated demand requires {extra_days} additional '
                    'capacity days under the current assumptions.'
                )
            else:
                st.success(
                    'Simulated demand fits the assumed contingency window.'
                )

st.divider()
st.markdown('<div id="maida-validation"></div>', unsafe_allow_html=True)
st.subheader('Model validation — held-out synthetic checks')
col1,col2,col3=st.columns(3)
from sklearn.metrics import mean_absolute_error, r2_score
p=model.predict(test[features]);baseline=np.full(len(test),df.iloc[:400].actual_non_routines.mean())
col1.metric('RF MAE',f'{mean_absolute_error(test.actual_non_routines,p):.2f}')
col2.metric('Baseline MAE',f'{mean_absolute_error(test.actual_non_routines,baseline):.2f}')
col3.metric('R²',f'{r2_score(test.actual_non_routines,p):.3f}')
chart=pd.DataFrame({'Actual':test.actual_non_routines.to_numpy(),'Predicted':p})
st.scatter_chart(chart,x='Actual',y='Predicted',color='#67b7ea')
st.caption('Model validation reflects artificially generated relationships, not real-world predictive capability.')
