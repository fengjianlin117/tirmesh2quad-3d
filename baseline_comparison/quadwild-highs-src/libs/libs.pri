############################ CONFIGURATION ############################

#DEFINES += COMISO_FIELD


############################ LIBRARY PATHS ############################

#Libraries
QUADRETOPOLOGY_PATH = $$PWD/quadretopology/
XFIELDTRACER_PATH   = $$PWD/xfield_tracer/
LIBIGL_PATH         = $$PWD/libigl/
VCGLIB_PATH         = $$PWD/vcglib/
GLEW_PATH           = $$PWD/glew/
COMISO_PATH         = $$PWD/CoMISo/
GMM_PATH            = $$PWD/CoMISo/gmm/
EIGEN_PATH          = $$PWD/eigen/

#GUI external libraries (needed only for field_computation and field_tracing projects)
ANTTWEAKBAR_PATH    = /opt/AntTweakBar/

#External libraries
BOOST_PATH          = /usr/include/boost/
# Gurobi replaced by HiGHS (MIT) -- no licence required.
HIGHS_PATH          = /mnt/data2/zzzhelper/wx/code/transfer_20260924/baseline_comparison/highs-src/install
