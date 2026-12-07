import re

path = '/Users/rafsan_temp/Library/CloudStorage/OneDrive-SeattleUniversity/SU Projects/PD Fall Detection/Mobility_Decline_Risk_Prediction_For_PD_Patients-main/New_Pipeline/parsonalization_report.tex'

with open(path, 'r') as f:
    content = f.read()

content = content.replace("we implemented", "I implemented")
content = content.replace("Initially, we considered", "Initially, I considered")
content = content.replace("we determined that", "I determined that")
content = content.replace("our modeling goals", "my modeling goals")
content = content.replace("we employed a strict", "I employed a strict")
content = content.replace("We stratified this split", "I stratified this split")
content = content.replace("our non-personalized baseline", "my non-personalized baseline")
content = content.replace("we create a flawless", "I create a flawless")
content = content.replace("our ultimate goal", "my ultimate goal")

with open(path, 'w') as f:
    f.write(content)

