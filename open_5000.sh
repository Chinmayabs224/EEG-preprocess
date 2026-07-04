#!/bin/bash
TOKEN=$(curl -s -X PUT "http://169.254.169.254/latest/api/token" -H "X-aws-ec2-metadata-token-ttl-seconds: 21600")
INST_ID=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/instance-id)
echo "Instance: $INST_ID"
SG_ID=$(aws ec2 describe-instances --instance-ids "$INST_ID" --query 'Reservations[0].Instances[0].SecurityGroups[0].GroupId' --output text)
echo "Security Group: $SG_ID"
aws ec2 authorize-security-group-ingress --group-id "$SG_ID" --protocol tcp --port 5000 --cidr 0.0.0.0/0 2>&1
echo "Done — port 5000 should be open now"
curl -s http://localhost:5000/health
