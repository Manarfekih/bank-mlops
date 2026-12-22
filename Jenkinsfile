
pipeline {
    agent any

    triggers {
        githubPush()
    }

    environment {
        IMAGE = "ghcr.io/manarfekih/bank-mlops"
    }

    stages {
        stage('Install') {
            steps {
                sh 'uv venv --clear --python 3.12 .venv'
                sh 'uv pip install --python .venv/bin/python -r requirements-dev.txt'
            }
        }

        stage('Prepare model') {
            steps {
                sh '.venv/bin/python -m ci.train_ci'
            }
        }

        stage('Test') {
            steps {
                sh '.venv/bin/pytest -v'
            }
        }

        stage('Build image') {
            steps {
                sh 'docker build -f docker/Dockerfile -t $IMAGE:latest .'
            }
        }

        stage('Push to GHCR') {
            when {
                branch 'develop'
            }
            steps {
                withCredentials([usernamePassword(
                    credentialsId: 'ghcr-credentials',
                    usernameVariable: 'GH_USER',
                    passwordVariable: 'GH_TOKEN'
                )]) {
                    sh 'echo $GH_TOKEN | docker login ghcr.io -u $GH_USER --password-stdin'
                    sh 'docker push $IMAGE:latest'
                }
            }
        }
    }
}
