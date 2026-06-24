import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# =========================================================================
# 1. 웹 페이지 기본 설정
# =========================================================================
st.set_page_config(page_title="SEM 몬테카를로 시뮬레이터", layout="wide")

# 한글 폰트 설정 (로컬 PC의 맑은 고딕 우선 적용)
plt.rcParams['font.family'] = ['Malgun Gothic', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# =========================================================================
# 2. 재료 데이터베이스 및 물리 설정
# =========================================================================
materials = {
    "고분자: PMMA": {"Z": 3.6, "A": 6.7, "rho": 1.18, "color": "limegreen"},
    "세라믹: SiO2": {"Z": 10.0, "A": 20.0, "rho": 2.20, "color": "orange"},
    "세라믹: ZrO2": {"Z": 24.7, "A": 41.07, "rho": 5.68, "color": "saddlebrown"},
    "금속: Al": {"Z": 13.0, "A": 26.98, "rho": 2.70, "color": "royalblue"},
    "금속: Cu": {"Z": 29.0, "A": 63.55, "rho": 8.96, "color": "purple"},
    "금속: Au": {"Z": 79.0, "A": 196.97, "rho": 19.32, "color": "red"}
}
material_names = list(materials.keys())

num_electrons = 100  
max_steps = 150     

# =========================================================================
# 3. 물리 엔진 (2D 계산)
# =========================================================================
@st.cache_data # Streamlit 속도 최적화를 위한 캐싱 (동일한 조건일 때 계산 생략)
def calculate_trajectories_2d(Z, A, rho, E0):
    tracks = []
    bse_count = 0
    np.random.seed(42) # 동일한 결과를 위해 시드 고정
    
    for _ in range(num_electrons):
        x, z = [0.0], [0.0]
        E = E0
        curr_x, curr_z = 0.0, 0.0
        cx, cy, cz = 0.0, 0.0, 1.0
        
        for step in range(max_steps):
            if E <= 0.5: break
            dE = -0.15 * (rho * Z / A) / (E**0.5)
            E += dE
            if E <= 0.5: break
                
            step_length = 0.05 * (E**1.5) / rho
            screen_param = 3.4e-3 * (Z**0.67) / E
            rn = np.random.rand()
            
            cos_theta = 1.0 - (2.0 * screen_param * rn) / (1.0 + screen_param - rn)
            cos_theta = np.clip(cos_theta, -1.0, 1.0)
            sin_theta = np.sqrt(1.0 - cos_theta**2)
            phi = 2.0 * np.pi * np.random.rand()
            
            if cz > 0.99999:
                cx_new = sin_theta * np.cos(phi)
                cy_new = sin_theta * np.sin(phi)
                cz_new = cos_theta
            else:
                denom = np.sqrt(1.0 - cz**2)
                cx_new = cx * cos_theta + sin_theta * (cx * cz * np.cos(phi) - cy * np.sin(phi)) / denom
                cy_new = cy * cos_theta + sin_theta * (cy * cz * np.cos(phi) + cx * np.sin(phi)) / denom
                cz_new = cz * cos_theta - sin_theta * denom * np.cos(phi)
                
            cx, cy, cz = cx_new, cy_new, cz_new
            curr_x += step_length * cx
            curr_z += step_length * cz
            
            x.append(curr_x)
            z.append(curr_z)
            
            if curr_z <= 0.0 and step > 0:
                bse_count += 1
               
        tracks.append((x, z))
    return tracks, (bse_count / num_electrons) * 100.0

# =========================================================================
# 4. 그래프 그리기 함수
# =========================================================================
def create_plot(mat_name, E0, title_prefix):
    mat = materials[mat_name]
    tracks, bse_ratio = calculate_trajectories_2d(mat["Z"], mat["A"], mat["rho"], E0)
    
    fig, ax = plt.subplots(figsize=(6, 5), dpi=100)
    
    all_x = np.array([x_val for t in tracks for x_val in t[0]])
    all_z = np.array([z_val for t in tracks for z_val in t[1]])
    max_r = max(np.abs(all_x).max(), all_z.max()) * 1.1 if len(all_x) > 0 else 1.0
    if max_r < 1: max_r = 1.0
    
    ax.set_xlim(-max_r, max_r)
    ax.set_ylim(max_r, -max_r * 0.15) 
    ax.axhline(0, color='black', linewidth=1.5, linestyle='-', zorder=1) 
    ax.axhspan(0, max_r, facecolor='whitesmoke', alpha=0.5, zorder=0)
    
    bse_color = 'red' if bse_ratio > 0 else 'black'
    ax.set_title(f"[{mat_name}] (Z={mat['Z']})\nBSE 검출 비율: {bse_ratio:.1f}%", fontsize=13, fontweight='bold', pad=10, color=bse_color)
    ax.set_xlabel("X 위치 (µm)", fontsize=11)
    ax.set_ylabel("깊이 Z (µm)", fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.6)

    for x, z in tracks:
        ax.plot(x, z, alpha=0.7, linewidth=1.0, color=mat["color"], zorder=3)
        
    return fig

# =========================================================================
# 5. Streamlit 웹 UI 구성 (세션 상태 적용 및 수정)
# =========================================================================
st.title("🔬 SEM 몬테카를로 2D 시뮬레이터")
st.markdown("전자 빔의 가속 전압과 재료를 변경한 후 **[Start]** 버튼을 눌러 산란 궤적을 확인하세요.")

# 💡 [핵심 추가] 그래프 결과를 브라우저 메모리에 유지하기 위한 초기화 설정
if "fig_A" not in st.session_state:
    st.session_state.fig_A = None
if "fig_B" not in st.session_state:
    st.session_state.fig_B = None

# 화면을 좌우 두 개의 컬럼으로 나눔
col1, col2 = st.columns(2)

with col1:
    st.subheader("시뮬레이터 A")
    mat_A = st.selectbox("재료 선택 (A)", material_names, index=1)
    E0_A = st.slider("가속전압 A [keV]", 5.0, 30.0, 20.0, 0.5)
    
    if st.button("🚀 Start A", use_container_width=True):
        with st.spinner('계산 중...'):
            # 생성된 그래프를 세션 상태에 저장합니다.
            st.session_state.fig_A = create_plot(mat_A, E0_A, "시뮬레이터 A")
            
    # 💡 버튼 클릭과 관계없이, 메모리에 그래프가 존재한다면 계속 화면에 그려줍니다.
    if st.session_state.fig_A is not None:
        st.pyplot(st.session_state.fig_A)
    else:
        st.info("조건을 설정하고 Start A를 누르세요.")

with col2:
    st.subheader("시뮬레이터 B")
    mat_B = st.selectbox("재료 선택 (B)", material_names, index=5)
    E0_B = st.slider("가속전압 B [keV]", 5.0, 30.0, 20.0, 0.5)
    
    if st.button("🚀 Start B", use_container_width=True):
        with st.spinner('계산 중...'):
            # 생성된 그래프를 세션 상태에 저장합니다.
            st.session_state.fig_B = create_plot(mat_B, E0_B, "시뮬레이터 B")
            
    # 💡 마찬가지로 메모리에 그래프가 존재한다면 계속 화면에 유지합니다.
    if st.session_state.fig_B is not None:
        st.pyplot(st.session_state.fig_B)
    else:    
        st.info("조건을 설정하고 Start B를 누르세요.")