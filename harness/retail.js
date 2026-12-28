// 客户凭据仅驻留本页，地址和付款信息通过本地表单提交。
const retail = {
  active:false, token:'', person:null, offset:0,
  async api(path,body){
    const res=await fetch('/api/retail/'+path,{method:body?'POST':'GET',
      headers:{'X-Customer-Token':this.token,'Content-Type':'application/json'},
      body:body?JSON.stringify(body):undefined})
    const data=await res.json()
    if(!res.ok)throw Error(typeof data.detail==='string'?data.detail:'请核对填写内容')
    return data
  },
  start(online){
    this.online=online
    this.active=true
    $('#retail').hidden=false
    $('#retailAdmin').hidden=false
    $('#customer').hidden=true
    $('#access').onsubmit=e=>{
      e.preventDefault()
      this.login(Object.fromEntries(new FormData(e.target)))
    }
    if(localTest){
      $('#accessHint').textContent='填写模拟邮箱，或填写姓名与邮编。'
      $('#enter').onclick=()=>this.login({email:$('#sample').value})
      $('#manual').onclick=()=>{
        $('#access').hidden=!$('#access').hidden
        if(!$('#access').hidden)$('#access [name=email]').focus()
      }
    }
    $('#directory').onclick=()=>this.directory()
    this.logout()
  },
  async samples(){
    const pick=$('#sample')
    $('#enter').disabled=true
    pick.replaceChildren()
    el(pick,'option','正在加载模拟客户…').value=''
    try{
      const rows=await admin('retail/customers?samples=true')
      if(!rows.length)throw Error('暂无可用的测试客户')
      pick.replaceChildren()
      for(const c of rows)el(pick,'option',c.name+' · '+c.statuses).value=c.email
      $('#enter').disabled=false
    }catch(e){
      if(!this.token){
        $('#quick').hidden=true;$('#access').hidden=false
        $('#identityError').textContent=e.message
      }
    }
  },
  async login(values){
    if(busy)return
    busy=true
    $('#identityError').textContent=''
    try{
      const result=await this.api('auth',values)
      this.token=result.token
      sid=result.session_id
      await this.refresh()
      $('#access').reset()
      $('#access').hidden=true;$('#quick').hidden=true
      this.welcome()
    }catch(e){
      if(this.token)this.logout()
      $('#identityError').textContent=e.message
    }finally{busy=false}
  },
  logout(){
    if(this.token)this.api('logout',{}).catch(()=>{})
    this.token='';this.person=null;identity=localTest?'选择模拟客户':'待核验模拟客户'
    $('#access').hidden=localTest;$('#quick').hidden=!localTest
    $('#identityError').textContent=''
    $('#account').hidden=true;$('#account').open=false
    $('#orderDesk').replaceChildren()
    $('#proposal').replaceChildren()
    $('#examples').replaceChildren()
    $('#status').textContent=identity
    box.disabled=true;box.value=''
    feed.replaceChildren();trace.replaceChildren()
    el(trace,'h3','τ²-Bench · 中文零售')
    if(localTest){
      this.samples()
      el(trace,'p','点击「巡检与审批」可直接查看告警和工单，在「τ² 测试身份与模拟交易」中可选择更多客户。','muted')
      say('选择一位模拟客户，点「开始测试」即可查单或咨询。切换客户请点「新会话」。')
      return
    }
    el(trace,'p','用终端显示的模拟邮箱登录。后台人员可在巡检与审批中查找其他测试身份。','muted')
    say('请先核验模拟客户身份。仅使用数据集资料，请勿填写真实个人信息。')
  },
  welcome(){
    box.disabled=false
    feed.replaceChildren();trace.replaceChildren()
    el(trace,'h3','查询与办理')
    el(trace,'p','可用单号查询，也可以打开订单与办理查看明细、替换规格和支付方式。业务提交前会展示确认单。','muted')
    say('身份已核验。您有 '+this.person.orders.length+' 笔订单。要查询哪一笔？')
    $('#examples').replaceChildren()
    const options=['我的订单有哪些？']
    if(this.online)options.push('退货和换货分别有什么条件？','怎么更换支付方式？')
    if(this.person.orders.length)options.unshift('查询订单 '+this.person.orders[0].单号)
    for(const q of options)el($('#examples'),'button',q).onclick=()=>{if(!busy){box.value=q;$('#ask').requestSubmit()}}
  },
  async refresh(){
    const id=this.token
    const person=await this.api('me')
    if(id!==this.token)return
    this.person=person
    identity=person.name.last_name+person.name.first_name+' · τ² 中文零售'
    $('#status').textContent=identity
    $('#account').hidden=false
    const root=$('#orderDesk')
    root.replaceChildren()
    const profile=el(root,'details')
    el(profile,'summary','查看模拟账户和默认地址')
    el(profile,'small',person.email+' · '+Object.values(person.address).join(' '))
    el(root,'small',Object.entries(person.methods).map(([k,m])=>k+' '+m.类型+(m.余额元!=null?' ¥'+m.余额元:'')).join(' / '))
    const row=el(root,'div','','row')
    const orders=el(row,'select');orders.id='orderPick';orders.setAttribute('aria-label','我的订单')
    for(const o of person.orders)el(orders,'option',o.单号+' · '+o.状态+' · '+o.商品).value=o.单号
    el(row,'button','修改默认地址').onclick=()=>this.form(root,null,'address')
    const info=el(root,'div');info.id='orderInfo'
    const action=el(root,'div');action.id='operation'
    const show=async()=>{
      const selected=orders.value
      if(!selected){info.textContent='暂无订单';return}
      try{
        const order=await this.api('orders/'+selected)
        if(selected!==orders.value||id!==this.token)return
        action.replaceChildren();info.replaceChildren()
        el(info,'strong',order.原单号+' · '+order.状态+' · 净支付 ¥'+order.实付元+' · '+order.支付方式)
        const shipping=el(info,'details')
        el(shipping,'summary','查看收货地址')
        el(shipping,'small',Object.values(order.收货地址).join(' '))
        if(order.运单号.length)el(info,'small','运单 · '+order.运单号.join('、'))
        for(const line of order.明细)el(info,'p',line.行号+'. '+line.商品+' '+line.规格号+' · '+Object.values(line.选项).join(' / ')+' · ¥'+line.单价元)
        const choices={pending:{cancel:'取消订单',shipping:'修改收货地址',payment:'更换支付方式',modify:'修改商品规格'},delivered:{return:'退货',exchange:'换货'}}
        for(const [key,label] of Object.entries(choices[order.原始状态]||{}))
          el(info,'button',label).onclick=()=>this.form(root,order,key)
        const receipts=el(info,'details');el(receipts,'summary','支付记录')
        for(const e of order.交易记录)el(receipts,'p',e.方式+' · '+(e.类别==='payment'?'支付':'退回')+' ¥'+e.金额元)
      }catch(e){info.textContent=e.message}
    }
    orders.onchange=show
    const catalog=el(root,'details')
    el(catalog,'summary','商品与可用规格')
    catalog.ontoggle=async()=>{
      if(!catalog.open||catalog.querySelector('select'))return
      try{
        const names=await this.api('products')
        const pick=el(catalog,'select');pick.setAttribute('aria-label','商品')
        for(const name of names)el(pick,'option',name)
        const results=el(catalog,'div')
        pick.onchange=async()=>{
          const key=pick.value
          try{
            const rows=await this.api('products?q='+encodeURIComponent(key))
            if(pick.value!==key)return
            results.replaceChildren()
            for(const r of rows)el(results,'p',this.variant(r)+(r.可选?'':' · 暂不可选'))
          }catch(e){results.textContent=e.message}
        }
        pick.onchange()
      }catch(e){el(catalog,'p',e.message,'risk')}
    }
    await show()
  },
  variant(r){return r.规格号+' · '+Object.values(r.选项).join(' / ')+' · ¥'+r.单价元},
  async form(root,order,action){
    const host=root.querySelector('#operation')
    host.replaceChildren()
    const form=el(host,'div','','report')
    const request={action,order_id:order?.单号||'',lines:[],replacements:[]}
    const select=(title,values)=>{
      const label=el(form,'label',title),pick=el(label,'select')
      el(pick,'option','请选择').value=''
      for(const [key,value] of Object.entries(values))el(pick,'option',value).value=key
      return pick
    }
    const fields={},rows=[]
    let reason,payment
    if(action==='address'||action==='shipping'){
      for(const [key,label] of Object.entries({country:'国家',state:'省份',city:'城市',address1:'详细地址',address2:'地址补充（可选）',zip:'邮编'})){
        const node=el(form,'input');node.placeholder=label;node.setAttribute('aria-label',label)
        node.value=(order?.收货地址||this.person.address)[key]||''
        fields[key]=node
      }
    }
    if(action==='cancel')reason=select('取消原因',{'no longer needed':'不再需要','ordered by mistake':'下错单'})
    if(['return','modify','exchange'].includes(action)){
      el(form,'p','一次选齐要办理的商品。未选择的行保持原状。')
      for(const line of order.明细){
        const title='第 '+line.行号+' 项 '+line.商品+' · '+line.规格号
        if(action==='return'){
          const checkbox=el(el(form,'label',title),'input');checkbox.type='checkbox'
          rows.push([line.行号,checkbox])
        }else{
          try{
            const all=await this.api('products?q='+line.规格号)
            const choices=Object.fromEntries(all.filter(x=>x.可选&&x.规格号!==line.规格号).map(x=>[x.规格号,this.variant(x)]))
            rows.push([line.行号,select(title,choices)])
          }catch(e){el(form,'p',e.message,'risk');return}
        }
      }
    }
    if(['return','modify','exchange','payment'].includes(action)){
      const choices=Object.entries(this.person.methods).filter(([key,m])=>action==='payment'?key!==order.支付方式:action!=='return'||key===order.支付方式||m.类型==='礼品卡')
      payment=select('支付或退款方式',Object.fromEntries(choices.map(([key,m])=>[key,key+' '+m.类型])))
    }
    const message=el(form,'p','','risk')
    const submit=el(form,'button','生成确认单','primary')
    submit.onclick=async()=>{
      submit.disabled=true
      try{
        if(reason)request.reason=reason.value
        if(payment)request.payment=payment.value
        if(Object.keys(fields).length)request.address=Object.fromEntries(Object.entries(fields).map(([k,node])=>[k,node.value]))
        request.lines=[];request.replacements=[]
        for(const [n,pick] of rows){
          if(action==='return'){if(pick.checked)request.lines.push(n)}
          else if(pick.value){request.lines.push(n);request.replacements.push(pick.value)}
        }
        const q=await this.api('proposals',request)
        $('#account').open=false
        this.present(q)
      }catch(e){message.textContent=e.message}
      finally{submit.disabled=false}
    }
  },
  present(q){
    const root=$('#proposal')
    root.replaceChildren()
    el(root,'strong','请核对模拟变更 · 5 分钟内有效')
    el(root,'p',q.preview)
    const error=el(root,'p','','risk')
    for(const [accepted,label] of [[true,'确认执行'],[false,'放弃']]){
      el(root,'button',label,accepted?'primary':'').onclick=async()=>{
        const buttons=root.querySelectorAll('button')
        buttons.forEach(b=>b.disabled=true)
        try{
          const r=await this.api('proposals/'+q.id+'/confirm',{accepted})
          root.replaceChildren()
          say((accepted?'系统回执 · ':'')+r.message);await this.refresh()
        }catch(e){error.textContent=e.message;buttons.forEach(b=>b.disabled=false)}
      }
    }
  },
  async directory(){
    const root=$('#customerList')
    root.replaceChildren()
    try{
      const customers=await admin('retail/customers?offset='+this.offset,null)
      for(const c of customers){
        const btn=el(root,'button',c.email+' · '+(c.statuses||'无订单'))
        btn.onclick=()=>{
          if(busy)return
          reset();tab(false);this.login({email:c.email})
        }
      }
      if(this.offset)el(root,'button','上一页').onclick=()=>{this.offset-=20;this.directory()}
      if(customers.length===20)el(root,'button','下一页').onclick=()=>{this.offset+=20;this.directory()}
    }catch(e){root.textContent=e.message}
  }
}
