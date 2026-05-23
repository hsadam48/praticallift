from __future__ import annotations

import io
import math
import random
import heapq
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

st.set_page_config(page_title="Practical Elevator Traffic Tool", page_icon="🛗", layout="wide")

@dataclass
class LiftBankInput:
    bank_name: str
    building_type: str
    floors_served: int
    population_served: int
    number_of_lifts: int
    car_capacity_persons: int
    rated_speed_mps: float
    floor_height_m: float
    door_time_s: float
    passenger_transfer_time_s: float
    acceleration_mps2: float
    jerk_mps3: float
    main_terminal_floor: int = 0
    fire_lift_car_width_mm: int = 1400
    fire_lift_car_depth_mm: int = 2200
    fire_lift_door_clear_mm: int = 1100
    pit_depth_m: float = 3.5
    overhead_m: float = 4.5

@dataclass
class Passenger:
    pid: int
    arrival: float
    origin: int
    destination: int
    direction: int
    assigned_car: int | None = None
    board_time: float | None = None
    exit_time: float | None = None
    wait_time: float | None = None
    journey_time: float | None = None

@dataclass(order=True)
class Event:
    time: float
    event_type: str = field(compare=False)
    passenger: Any = field(default=None, compare=False)

DEFAULT_BANKS = pd.DataFrame([
    {"bank_name":"Tower A Passenger Lifts","building_type":"Office","floors_served":33,"population_served":963,"number_of_lifts":4,"car_capacity_persons":21,"rated_speed_mps":4.0,"floor_height_m":3.4,"door_time_s":10.0,"passenger_transfer_time_s":1.2,"acceleration_mps2":1.0,"jerk_mps3":1.5,"main_terminal_floor":0,"fire_lift_car_width_mm":1400,"fire_lift_car_depth_mm":2200,"fire_lift_door_clear_mm":1100,"pit_depth_m":3.5,"overhead_m":4.5},
    {"bank_name":"Tower B Passenger Lifts","building_type":"Office","floors_served":37,"population_served":1077,"number_of_lifts":4,"car_capacity_persons":21,"rated_speed_mps":4.0,"floor_height_m":3.4,"door_time_s":10.0,"passenger_transfer_time_s":1.2,"acceleration_mps2":1.0,"jerk_mps3":1.5,"main_terminal_floor":0,"fire_lift_car_width_mm":1400,"fire_lift_car_depth_mm":2200,"fire_lift_door_clear_mm":1100,"pit_depth_m":3.5,"overhead_m":4.5},
])

TRAFFIC_PROFILES: Dict[str, Dict[str, float | str]] = {
    "Office Morning Up-Peak": {"arrival_rate_per_sec":0.25,"incoming":0.85,"outgoing":0.05,"interfloor":0.10,"target_interval_s":30.0,"target_hc_percent":12.0,"description":"Morning office traffic from lobby to upper floors."},
    "Office Lunch / Two-Way": {"arrival_rate_per_sec":0.30,"incoming":0.40,"outgoing":0.40,"interfloor":0.20,"target_interval_s":35.0,"target_hc_percent":11.0,"description":"Lunch traffic with mixed up, down and inter-floor movement."},
    "Residential Mixed": {"arrival_rate_per_sec":0.18,"incoming":0.55,"outgoing":0.25,"interfloor":0.20,"target_interval_s":45.0,"target_hc_percent":7.5,"description":"Typical residential mixed traffic."},
}

def calculate_flight_time(distance_m: float, v_max: float, acceleration: float, jerk: float) -> float:
    if distance_m <= 0:
        return 0.0
    v_max = max(v_max, 0.1)
    acceleration = max(acceleration, 0.1)
    jerk = max(jerk, 0.1)
    distance_to_reach_speed = (v_max ** 2 / acceleration) + (v_max * (acceleration / jerk))
    if distance_m >= distance_to_reach_speed:
        return (distance_m / v_max) + (v_max / acceleration) + (acceleration / jerk)
    return 2 * math.sqrt(distance_m / acceleration) + (acceleration / jerk)

def run_practical_traffic_check(bank: LiftBankInput, control_method: str) -> Dict[str, float | str]:
    passenger_load = max(2.0, bank.car_capacity_persons * 0.80)
    floors = max(1, bank.floors_served - 1)
    probable_stops = floors * (1 - (1 - 1 / floors) ** passenger_load)
    highest_reversal_floor = floors - sum((i / floors) ** passenger_load for i in range(1, floors))
    single_floor_time = calculate_flight_time(bank.floor_height_m, bank.rated_speed_mps, bank.acceleration_mps2, bank.jerk_mps3)
    rtt = 2 * highest_reversal_floor * single_floor_time + probable_stops * bank.door_time_s + 2 * passenger_load * bank.passenger_transfer_time_s
    awt_factor = 0.33
    if control_method == "Destination Control":
        rtt *= 0.88
        awt_factor = 0.28
    interval = rtt / max(1, bank.number_of_lifts)
    five_min_capacity = (300 * passenger_load * bank.number_of_lifts) / max(1.0, rtt)
    hc_percent = (five_min_capacity / max(1, bank.population_served)) * 100
    return {"Lift Bank":bank.bank_name,"Building Type":bank.building_type,"Control":control_method,"RTT (s)":round(rtt,1),"Interval (s)":round(interval,1),"AWT Approx. (s)":round(interval*awt_factor,1),"Probable Stops":round(probable_stops,1),"5-min HC (persons)":round(five_min_capacity,0),"5-min HC (%)":round(hc_percent,2)}

def practical_status(row: Dict[str, float | str], profile: Dict[str, float | str]) -> str:
    interval=float(row["Interval (s)"]); hc=float(row["5-min HC (%)"])
    target_interval=float(profile["target_interval_s"]); target_hc=float(profile["target_hc_percent"])
    if interval <= target_interval and hc >= target_hc: return "OK"
    if interval <= target_interval*1.25 and hc >= target_hc*0.80: return "Review"
    return "Improve"

def practical_recommendation(row: Dict[str, float | str], profile: Dict[str, float | str]) -> str:
    interval=float(row["Interval (s)"]); hc=float(row["5-min HC (%)"])
    target_interval=float(profile["target_interval_s"]); target_hc=float(profile["target_hc_percent"])
    comments=[]
    if interval > target_interval: comments.append("Interval is high. Review number of lifts, speed, zoning, or control system.")
    if hc < target_hc: comments.append("Handling capacity is low. Review lift quantity, car capacity, or population assumptions.")
    return "Acceptable for preliminary review." if not comments else " ".join(comments)

def fire_lift_practical_check(bank: LiftBankInput) -> Dict[str, str | int | float]:
    width_ok=bank.fire_lift_car_width_mm>=1400; depth_ok=bank.fire_lift_car_depth_mm>=2134; door_ok=bank.fire_lift_door_clear_mm>=1100; pit_ok=bank.pit_depth_m>=3.5
    status="OK for preliminary review" if all([width_ok,depth_ok,door_ok,pit_ok]) else "Review required"
    return {"Lift Bank":bank.bank_name,"Fire Lift Car W x D (mm)":f"{bank.fire_lift_car_width_mm} x {bank.fire_lift_car_depth_mm}","Door Clear Opening (mm)":bank.fire_lift_door_clear_mm,"Pit Depth (m)":bank.pit_depth_m,"Width Check":"OK" if width_ok else "Review","Stretcher Depth Check":"OK" if depth_ok else "Review","Door Check":"OK" if door_ok else "Review","Pit Check":"OK" if pit_ok else "Review","Status":status}

def shaft_practical_check(bank: LiftBankInput) -> Dict[str, str | int | float]:
    car_w=900+bank.car_capacity_persons*45; car_d=1100+bank.car_capacity_persons*55
    bank_w=(car_w+900)*bank.number_of_lifts+600; shaft_d=car_d+900
    min_oh=(4200+(bank.rated_speed_mps**2/(2*9.81))*1000+700)/1000
    return {"Lift Bank":bank.bank_name,"Estimated Car W x D (mm)":f"{int(car_w)} x {int(car_d)}","Estimated Bank Width (mm)":int(bank_w),"Estimated Shaft Depth (mm)":int(shaft_d),"Provided OH (m)":bank.overhead_m,"Estimated Min OH (m)":round(min_oh,2),"OH Status":"OK" if bank.overhead_m>=min_oh else "Review","Pit Status":"OK" if bank.pit_depth_m>=3.5 else "Review"}

class PracticalElevatorSimulation:
    def __init__(self, bank: LiftBankInput, profile: Dict[str, float | str], horizon: int, seed: int=42):
        self.bank=bank; self.profile=profile; self.horizon=horizon; self.rng=random.Random(seed); self.np_rng=np.random.default_rng(seed)
        self.events=[]; self.completed=[]; self.car_floors=[bank.main_terminal_floor]*max(1,bank.number_of_lifts); self.car_available_at=[0.0]*max(1,bank.number_of_lifts)
    def generate_passengers(self):
        rate=float(self.profile["arrival_rate_per_sec"]); now=0.0; pid=1; floors=list(range(0,max(2,self.bank.floors_served)))
        while now < self.horizon:
            now += float(self.np_rng.exponential(1.0/max(rate,0.001)))
            if now >= self.horizon: break
            x=self.rng.random(); incoming=float(self.profile["incoming"]); outgoing=float(self.profile["outgoing"]); mt=self.bank.main_terminal_floor
            if x < incoming:
                origin=mt; destination=self.rng.choice([f for f in floors if f != origin])
            elif x < incoming + outgoing:
                origin=self.rng.choice([f for f in floors if f != mt]); destination=mt
            else:
                origin=self.rng.choice(floors); destination=self.rng.choice(floors)
                while destination == origin: destination=self.rng.choice(floors)
            direction=1 if destination > origin else -1
            heapq.heappush(self.events, Event(now, "PASSENGER", passenger=Passenger(pid, now, origin, destination, direction)))
            pid += 1
    def select_best_car(self, p: Passenger) -> int:
        best=0; best_eta=float("inf")
        for i, floor in enumerate(self.car_floors):
            t=calculate_flight_time(abs(p.origin-floor)*self.bank.floor_height_m,self.bank.rated_speed_mps,self.bank.acceleration_mps2,self.bank.jerk_mps3)
            eta=max(p.arrival,self.car_available_at[i])+t
            if eta < best_eta: best_eta=eta; best=i
        return best
    def run(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        self.generate_passengers()
        while self.events:
            ev=heapq.heappop(self.events)
            if ev.event_type != "PASSENGER": continue
            p=ev.passenger; car=self.select_best_car(p); p.assigned_car=car+1
            start=max(p.arrival,self.car_available_at[car])
            to_origin=calculate_flight_time(abs(p.origin-self.car_floors[car])*self.bank.floor_height_m,self.bank.rated_speed_mps,self.bank.acceleration_mps2,self.bank.jerk_mps3)
            board=start+to_origin+self.bank.door_time_s/2
            trip=calculate_flight_time(abs(p.destination-p.origin)*self.bank.floor_height_m,self.bank.rated_speed_mps,self.bank.acceleration_mps2,self.bank.jerk_mps3)
            exit_time=board+trip+self.bank.door_time_s/2+self.bank.passenger_transfer_time_s
            p.board_time=round(board,2); p.exit_time=round(exit_time,2); p.wait_time=round(board-p.arrival,2); p.journey_time=round(exit_time-p.arrival,2)
            self.car_floors[car]=p.destination; self.car_available_at[car]=exit_time; self.completed.append(p)
        df=pd.DataFrame([p.__dict__ for p in self.completed])
        if df.empty: return df, pd.DataFrame([{"Message":"No passengers generated. Increase horizon or arrival rate."}])
        summary=pd.DataFrame([{"Passengers Completed":len(df),"Mean Waiting Time (s)":round(df["wait_time"].mean(),1),"90th Percentile Waiting Time (s)":round(df["wait_time"].quantile(0.9),1),"Mean Journey Time (s)":round(df["journey_time"].mean(),1),"Max Waiting Time (s)":round(df["wait_time"].max(),1)}])
        return df, summary

def dataframe_to_pdf_table(df: pd.DataFrame, max_rows: int=35):
    styles=getSampleStyleSheet(); cell=ParagraphStyle("Cell",parent=styles["Normal"],fontSize=7,leading=8); head=ParagraphStyle("Header",parent=styles["Normal"],fontSize=7,leading=8,textColor=colors.white,fontName="Helvetica-Bold")
    clean=df.head(max_rows).copy().fillna(""); data=[[Paragraph(str(c),head) for c in clean.columns]]+[[Paragraph(str(v),cell) for v in row] for row in clean.values.tolist()]
    tbl=Table(data, colWidths=[780/max(1,len(clean.columns))]*len(clean.columns))
    tbl.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#1E3A8A")),("GRID",(0,0),(-1,-1),0.25,colors.HexColor("#CBD5E1")),("PADDING",(0,0),(-1,-1),3),("VALIGN",(0,0),(-1,-1),"MIDDLE")]))
    return tbl

def create_pdf_report(project_name, prepared_by, input_df, results_df, fire_df, shaft_df, simulation_summary_df=None):
    buffer=io.BytesIO(); doc=SimpleDocTemplate(buffer,pagesize=landscape(A4),rightMargin=25,leftMargin=25,topMargin=30,bottomMargin=30)
    styles=getSampleStyleSheet(); title=ParagraphStyle("TitleStyle",parent=styles["Title"],fontSize=15,textColor=colors.HexColor("#0F172A"),alignment=0); sub=ParagraphStyle("Subtitle",parent=styles["Normal"],fontSize=8,textColor=colors.HexColor("#475569")); sec=ParagraphStyle("Sec",parent=styles["Heading2"],fontSize=10,textColor=colors.HexColor("#1E3A8A"),spaceBefore=10,spaceAfter=5)
    elements=[Paragraph("Practical Elevator Traffic Review Report",title),Paragraph(f"Project: {project_name}",sub),Paragraph(f"Prepared By: {prepared_by}",sub),Paragraph("Purpose: preliminary review, option comparison, and coordination support.",sub),Paragraph("Note: final traffic results, fire lift compliance and shaft sizes must be verified by the elevator specialist.",sub),Spacer(1,8),Paragraph("1. Project Inputs",sec),dataframe_to_pdf_table(input_df),Paragraph("2. Practical Traffic Results",sec),dataframe_to_pdf_table(results_df),Paragraph("3. Fire Lift Preliminary Check",sec),dataframe_to_pdf_table(fire_df),Paragraph("4. Shaft / Pit / Overhead Review",sec),dataframe_to_pdf_table(shaft_df)]
    if simulation_summary_df is not None and not simulation_summary_df.empty:
        elements += [Paragraph("5. Passenger Simulation Summary",sec), dataframe_to_pdf_table(simulation_summary_df)]
    doc.build(elements); buffer.seek(0); return buffer.getvalue()

def build_excel_report(input_df, results_df, fire_df, shaft_df, simulation_summary_df, passenger_df):
    buffer=io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        input_df.to_excel(writer, sheet_name="Inputs", index=False); results_df.to_excel(writer, sheet_name="Traffic Results", index=False); fire_df.to_excel(writer, sheet_name="Fire Lift Check", index=False); shaft_df.to_excel(writer, sheet_name="Shaft OH Pit Check", index=False)
        if simulation_summary_df is not None and not simulation_summary_df.empty: simulation_summary_df.to_excel(writer, sheet_name="Simulation Summary", index=False)
        if passenger_df is not None and not passenger_df.empty: passenger_df.head(5000).to_excel(writer, sheet_name="Passenger Logs", index=False)
    buffer.seek(0); return buffer.getvalue()

st.title("🛗 Practical Elevator Traffic Review Tool")
st.caption("A project-oriented tool for quick lift traffic review, shaft coordination, fire lift checks, and passenger simulation.")

with st.sidebar:
    st.header("Project")
    project_name=st.text_input("Project Name", "Radiant Tower")
    prepared_by=st.text_input("Prepared By", "ATGC Engineering")
    st.header("Traffic Scenario")
    profile_name=st.selectbox("Profile", list(TRAFFIC_PROFILES.keys()))
    active_profile=TRAFFIC_PROFILES[profile_name]
    st.info(str(active_profile["description"]))
    st.header("Simulation")
    sim_horizon=st.number_input("Simulation Duration (seconds)", min_value=300, max_value=7200, value=1200, step=300)
    seed=st.number_input("Random Seed", min_value=1, max_value=999999, value=42, step=1)

st.markdown("## 1. Lift Bank Inputs")
st.write("Enter each tower or lift bank as one row. Keep values realistic for preliminary coordination.")
input_df=st.data_editor(DEFAULT_BANKS, num_rows="dynamic", use_container_width=True, hide_index=True)
input_df=input_df.dropna(subset=["bank_name"]).copy()
int_cols=["floors_served","population_served","number_of_lifts","car_capacity_persons","main_terminal_floor","fire_lift_car_width_mm","fire_lift_car_depth_mm","fire_lift_door_clear_mm"]
float_cols=["rated_speed_mps","floor_height_m","door_time_s","passenger_transfer_time_s","acceleration_mps2","jerk_mps3","pit_depth_m","overhead_m"]
for col in int_cols: input_df[col]=pd.to_numeric(input_df[col], errors="coerce").fillna(0).astype(int)
for col in float_cols: input_df[col]=pd.to_numeric(input_df[col], errors="coerce").fillna(0.0).astype(float)
banks=[LiftBankInput(**row) for row in input_df.to_dict(orient="records")]
if not banks:
    st.error("Please enter at least one lift bank."); st.stop()

st.markdown("## 2. Practical Traffic Results")
rows=[]
for bank in banks:
    for control in ["Conventional", "Destination Control"]:
        row=run_practical_traffic_check(bank, control); row["Status"]=practical_status(row, active_profile); row["Recommendation"]=practical_recommendation(row, active_profile); rows.append(row)
results_df=pd.DataFrame(rows); st.dataframe(results_df, use_container_width=True, hide_index=True)
k1,k2,k3,k4=st.columns(4); k1.metric("Total Lift Banks", len(banks)); k2.metric("Total Lifts", int(input_df["number_of_lifts"].sum())); k3.metric("Best Interval", f"{results_df['Interval (s)'].min():.1f} s"); k4.metric("Best Handling Capacity", f"{results_df['5-min HC (%)'].max():.2f}%")

st.markdown("## 3. Fire Lift Practical Check")
fire_df=pd.DataFrame([fire_lift_practical_check(bank) for bank in banks]); st.dataframe(fire_df, use_container_width=True, hide_index=True)

st.markdown("## 4. Shaft / Pit / Overhead Practical Check")
shaft_df=pd.DataFrame([shaft_practical_check(bank) for bank in banks]); st.dataframe(shaft_df, use_container_width=True, hide_index=True)

st.markdown("## 5. Passenger Simulation")
selected_bank_name=st.selectbox("Select lift bank for simulation", input_df["bank_name"].tolist())
selected_bank=next(bank for bank in banks if bank.bank_name == selected_bank_name)
if st.button("Run Practical Simulation", type="primary"):
    simulator=PracticalElevatorSimulation(selected_bank, active_profile, horizon=int(sim_horizon), seed=int(seed))
    passenger_df, simulation_summary_df=simulator.run()
    st.session_state["passenger_df"]=passenger_df; st.session_state["simulation_summary_df"]=simulation_summary_df
if "simulation_summary_df" in st.session_state:
    simulation_summary_df=st.session_state["simulation_summary_df"]; passenger_df=st.session_state["passenger_df"]
    st.subheader("Simulation Summary"); st.dataframe(simulation_summary_df, use_container_width=True, hide_index=True)
    if not passenger_df.empty:
        c1,c2=st.columns(2)
        with c1: st.write("Waiting Time Sample"); st.bar_chart(passenger_df["wait_time"].head(300))
        with c2: st.write("Destination Distribution"); dest_counts=passenger_df.groupby("destination")["pid"].count().reset_index(name="passengers"); st.bar_chart(dest_counts, x="destination", y="passengers")
        st.subheader("Passenger Log"); st.dataframe(passenger_df.head(500), use_container_width=True, hide_index=True)
else:
    simulation_summary_df=None; passenger_df=None

st.markdown("## 6. Export")
pdf_bytes=create_pdf_report(project_name, prepared_by, input_df, results_df, fire_df, shaft_df, simulation_summary_df)
excel_bytes=build_excel_report(input_df, results_df, fire_df, shaft_df, simulation_summary_df, passenger_df)
e1,e2,e3=st.columns(3)
with e1: st.download_button("Download PDF", data=pdf_bytes, file_name="practical_elevator_traffic_review.pdf", mime="application/pdf", use_container_width=True)
with e2: st.download_button("Download Excel", data=excel_bytes, file_name="practical_elevator_traffic_review.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)
with e3: st.download_button("Download CSV", data=results_df.to_csv(index=False).encode("utf-8-sig"), file_name="practical_traffic_results.csv", mime="text/csv", use_container_width=True)
st.warning("Practical note: Use this tool for early-stage review, project coordination and option comparison. Final lift selection, fire lift compliance, shaft dimensions and traffic analysis shall be confirmed by the elevator specialist.")
