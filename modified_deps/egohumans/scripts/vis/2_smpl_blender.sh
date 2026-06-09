cd ../../egohumans

###----------------------------------------------------------------
RUN_FILE='tools/vis/smpl_blender.py'

if [ -z "${SEQUENCE_ROOT_DIR}" ]; then
    if [ -d "/work/courses/digital_human/team5" ]; then
        SEQUENCE_ROOT_DIR='/work/courses/digital_human/team5/data'
    else
        SEQUENCE_ROOT_DIR='/media/aloha/fb810fba-5991-41ef-80b6-a80f5485f551/data'
    fi
fi

###------------------------------------------------------------------
BIG_SEQUENCE='01_tagging'; SEQUENCE='001_tagging'; DEVICES=0,
# BIG_SEQUENCE='02_legoassemble'; SEQUENCE='001_legoassemble'; DEVICES=0,
# BIG_SEQUENCE='03_fencing'; SEQUENCE='001_fencing'; DEVICES=0,
# BIG_SEQUENCE='07_tennis'; SEQUENCE='001_tennis'; DEVICES=0,

###------------------------------------------------------------------
OUTPUT_DIR=$SEQUENCE_ROOT_DIR/$BIG_SEQUENCE/$SEQUENCE/processed_data
mkdir -p ${OUTPUT_DIR};
SEQUENCE_PATH=$SEQUENCE_ROOT_DIR/$BIG_SEQUENCE/$SEQUENCE

###--------------------------visualize SMPL meshes-----------------------------
START_TIME=1
# END_TIME=-1
END_TIME=5

CUDA_VISIBLE_DEVICES=${DEVICES} python $RUN_FILE \
                    --sequence_path ${SEQUENCE_PATH} \
                    --output_path $OUTPUT_DIR \
                    --start_time $START_TIME \
                    --end_time $END_TIME \
                    --render_aria \


