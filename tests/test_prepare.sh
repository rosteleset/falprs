#!/bin/bash

BASEDIR=$(realpath `dirname $0`)

# Load configuration from file if exists, like the build and update scripts
if [ -f "$BASEDIR/../scripts/.env" ]; then
    source "$BASEDIR/../scripts/.env"
elif [ -f "$BASEDIR/../.env" ]; then
    source "$BASEDIR/../.env"
fi

# External variables used in the script

# PG_PORT - PostgreSQL port
# FALPRS_BIN - path to the service binary under test

pg_port="${pg_port:=5432}"
falprs_bin=$(realpath -m "${FALPRS_BIN:-$BASEDIR/../target/release/falprs}")
if [ ! -x "$falprs_bin" ]; then
    echo "Error: the service binary $falprs_bin is not found; build it first"
    exit 1
fi
echo "Testing $falprs_bin"

sudo -u postgres psql < $BASEDIR/prepare_data.sql
$BASEDIR/../scripts/sql_frs.sh $BASEDIR/.env.tests
$BASEDIR/../scripts/sql_lprs.sh $BASEDIR/.env.tests
# A second FRS stream group, for checks that a stream group cannot touch another one's objects
sudo -u postgres psql -d test_frs -c "insert into vstream_groups(group_name, auth_token) values ('test-group-2', '8a5c1e3e-5f4b-4c4e-9a43-2d6f0c1b7e21') on conflict do nothing"
mkdir -p /tmp/test_falprs/static
cp --update=none $BASEDIR/images/* /tmp/test_falprs/static/

# The service writes test images to its current directory
cd "$(dirname "$falprs_bin")"
cp --update=none $BASEDIR/test_config.toml /tmp/test_falprs
sed -i 's/:5432/:'"$pg_port"'/' /tmp/test_falprs/test_config.toml
"$falprs_bin" -c /tmp/test_falprs/test_config.toml & echo $! > /tmp/test_falprs/falprs.pid
