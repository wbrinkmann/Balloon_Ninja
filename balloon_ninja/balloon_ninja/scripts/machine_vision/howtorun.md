**visualize_detector.py**
cd ~/ros2_ws/src/Balloon_Ninja/balloon_ninja/balloon_ninja/scripts

env -u GTK_PATH -u QT_QPA_PLATFORMTHEME \
GSETTINGS_SCHEMA_DIR=/usr/share/glib-2.0/schemas \
XDG_DATA_DIRS=/usr/local/share:/usr/share \
QT_STYLE_OVERRIDE=Fusion \
/usr/bin/python3 -m machine_vision.visualize_detector