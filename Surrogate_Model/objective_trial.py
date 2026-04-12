from OpportunityOptimization_MedDevices.data_utilities.data_source_factory import create_device_data_source
from OpportunityOptimization_MedDevices.data_utilities.data_config import include_only
from sklearn.ensemble import RandomForestRegressor
import pandas as pd

medical_specialties =["Anesthesiology", "Cardiovascular", "Clinical Chemistry", "Dental", "Ear, Nose, and Throat", 
                      "Gastroenterology and Urology", "General and Plastic Surgery", "General Hospital and Personal Use", 
                      "Hematology", "Immunology", "Microbiology", "Neurology", "Obstetrical and Gynecological", 
                      "Ophthalmic", "Orthopedic", "Pathology","Physical Medicine", "Radiology", "Clinical Toxicology"]
intended_use = ["Diagnostic","Monitoring","Prosthetic","Surgical","Therapeutic","Miscellaneous"]
num_devices = 2206

def getdata(id) -> None:
    data_source = create_device_data_source()
    datapoints = data_source.get_datapoints_by_id(id)
    print(datapoints)


def create_x():
    include_only(["medical_specialties","intended_use"])
    template_rows = []
    for spec in medical_specialties:
        for use in intended_use:
            template_rows.append({
                "medical_specialty": spec,
                "intended_use": use
            })
    template_df = pd.DataFrame(template_rows)
    # template_df is a panda data frame with two columns, medical_specialty and intended_use, and 114 rows 
        # with the rows consisting of every possible combination between a medical specialy and a use
    
    # One-hot encode the full template
    template_encoded = pd.get_dummies(
        template_df,
        columns=["medical_specialty", "intended_use"],
        drop_first=False
    )
    design_columns = template_encoded.columns.tolist()
    # design_columns now contains 25 columns: 19 for each medical specialy and 6 for each intended use
    x_rows = []
    for i in range(num_devices):
        vals = getdata(i)
        row_df = pd.DataFrame([{
            "medical_specialty": vals[0],
            "intended_use": vals[1]
            }])
        row_encoded = pd.get_dummies(row_df,columns=["medical_specialty", "intended_use"],drop_first=False)
        x_i = row_encoded.reindex(columns=design_columns, fill_value=0)
        x_rows.append(x_i)
    #Combine all rows into one DataFrame
    x = pd.concat(x_rows, ignore_index=True)
    return x

def feasibility_scores():
    include_only("feasibility")
    feasibility = []
    for i in range(num_devices):
        f = getdata(i)
        feasibility.append(f)
    return feasibility

def alignment_scores():
    include_only("research_alignment")
    alignment = []
    for i in range (num_devices):
        a = getdata(i)
        alignment.append(a)
    return alignment

def health_potential_scores():
    include_only("global_health_potential")
    potential = []
    for i in range (num_devices):
        p = getdata(i)
        potential.append(p)
    return potential

def alternative_effectiveness_scores():
    include_only("alternative_effectiveness")
    effectiveness = []
    for i in range (num_devices):
        e = getdata(i)
        effectiveness.append(e)
    return effectiveness

def train_surrogate():
    X = create_x()
    y_f = feasibility_scores()
    y_a = alignment_scores()
    y_p = health_potential_scores()
    y_e = alternative_effectiveness_scores()
    # Surrogate for feasibility
    model_f = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        random_state=42
    )
    model_f.fit(X, y_f)

    # Surrogate for research alignment
    model_a = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        random_state=42
    )
    model_a.fit(X, y_a)

    # Surrogate for global health potential
    model_p = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        random_state=42
    )
    model_p.fit(X, y_p)

    # Surrogate for low-income alternative effectivness
    model_e = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        random_state=42
    )
    model_e.fit(X, y_e) 
    
    return model_f,model_a,model_p,model_e



if __name__ == "__main__":
    create_x()