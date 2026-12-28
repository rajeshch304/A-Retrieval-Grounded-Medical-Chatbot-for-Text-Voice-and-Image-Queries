from app.agent import graph
#first create the thread
config={"configurable":{"thread_id":"user_123"}}

result=graph.invoke(
    {
        "question":"what causes headaches?",
        "history":[],
        "image_description":"",
        "kb":[],
        "web":[],
        "answer":"",
        "route":""   
    },
    config=config
    

)
print("Final result:",result)